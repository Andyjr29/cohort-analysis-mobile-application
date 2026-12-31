"""Cohortes, survie et segmentation.

ATTENTION : dates, canal et activité hors J1/J7 sont SIMULÉS (voir event_generator).
La segmentation n'utilise que les variables observées.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import polars as pl
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from event_generator import CHURN_GAP, HORIZON

CENSOR_DAY = HORIZON - CHURN_GAP + 1  # dernier jour où un churn est constatable
COHORT_KEYS = {
    "semaine": "CAST(date_trunc('week', install_date) AS DATE)",
    "canal": "channel",
    "version": "version",
}


def retention_long(events: pl.DataFrame, by: str = "semaine") -> pl.DataFrame:
    """Taux de rétention par cohorte et par jour (J0..J30), format long."""
    key = COHORT_KEYS[by]  # liste fermée : aucune saisie libre dans le SQL
    return duckdb.sql(f"""
        WITH sizes AS (
            SELECT {key} AS cohort, COUNT(*) AS size
            FROM events WHERE event = 'install' GROUP BY 1
        ),
        active AS (
            SELECT {key} AS cohort, day, COUNT(DISTINCT userid) AS users
            FROM events WHERE event = 'session' GROUP BY 1, 2
        )
        SELECT cohort, day, size, users, users / size AS retention
        FROM active JOIN sizes USING (cohort)
        ORDER BY cohort, day
    """).pl()


def retention_matrix(events: pl.DataFrame, by: str = "semaine") -> pl.DataFrame:
    """Une ligne par cohorte, une colonne par jour."""
    long = retention_long(events, by)
    matrix = long.pivot(on="day", index=["cohort", "size"], values="retention").sort("cohort")
    days = sorted((c for c in matrix.columns if c.isdigit()), key=int)
    return matrix.select("cohort", "size", *days)


def survival_table(events: pl.DataFrame) -> pl.DataFrame:
    """Une ligne par utilisateur : durée en jours et indicateur de churn.

    Churn : au moins CHURN_GAP jours sans activité avant la fin du suivi.
    Les autres utilisateurs sont censurés à CENSOR_DAY.
    """
    churn = events.filter(pl.col("event") == "churn").select("userid", churn_day="day")
    return (
        events.filter(pl.col("event") == "install")
        .select("userid", "version", "channel")
        .join(churn, on="userid", how="left")
        .with_columns(
            duration=pl.col("churn_day").fill_null(CENSOR_DAY),
            churned=pl.col("churn_day").is_not_null().cast(pl.Int8),
        )
        .drop("churn_day")
        .sort("userid")
    )


def kaplan_meier(surv: pl.DataFrame, by: str) -> dict[str, KaplanMeierFitter]:
    """Une courbe de Kaplan-Meier par modalité de `by`."""
    curves = {}
    for value in sorted(surv[by].unique().to_list()):
        group = surv.filter(pl.col(by) == value)
        curves[value] = KaplanMeierFitter(label=value).fit(
            group["duration"].to_numpy(), group["churned"].to_numpy()
        )
    return curves


def logrank_pvalue(surv: pl.DataFrame, by: str) -> float:
    result = multivariate_logrank_test(
        surv["duration"].to_numpy(), surv[by].to_numpy(), surv["churned"].to_numpy()
    )
    return float(result.p_value)


def cox_design(surv: pl.DataFrame) -> pd.DataFrame:
    """Variables indicatrices (références : gate_30, organic).

    sum_gamerounds est volontairement exclu : il se cumule pendant le suivi, donc
    les joueurs restés plus longtemps en ont mécaniquement davantage.
    """
    channels = sorted(set(surv["channel"].unique().to_list()) - {"organic"})
    dummies = [(pl.col("channel") == c).cast(pl.Int8).alias(f"canal_{c}") for c in channels]
    version = (pl.col("version") == "gate_40").cast(pl.Int8).alias("gate_40")
    return surv.select("duration", "churned", version, *dummies).to_pandas()


def fit_cox(surv: pl.DataFrame) -> CoxPHFitter:
    """Modèle de Cox sur la version et le canal."""
    return CoxPHFitter().fit(cox_design(surv), duration_col="duration", event_col="churned")


def _features(users: pl.DataFrame) -> np.ndarray:
    matrix = users.select(
        pl.col("sum_gamerounds").log1p(),
        pl.col("retention_1").cast(pl.Float64),
        pl.col("retention_7").cast(pl.Float64),
    ).to_numpy()
    return StandardScaler().fit_transform(matrix)


def silhouette_by_k(
    users: pl.DataFrame, ks: tuple[int, ...] = (2, 3, 4, 5, 6), seed: int = 42
) -> pl.DataFrame:
    """Score de silhouette (échantillon de 10 000) pour chaque nombre de groupes."""
    x = _features(users)
    size = min(10_000, len(x))
    scores = [
        silhouette_score(
            x,
            KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x),
            sample_size=size,
            random_state=seed,
        )
        for k in ks
    ]
    return pl.DataFrame({"k": list(ks), "silhouette": scores})


def _persona_name(ret_j1: float, ret_j7: float, median_rounds: float, overall: float) -> str:
    if ret_j7 >= 0.5:
        return "Fidèles engagés" if median_rounds > 2 * overall else "Fidèles occasionnels"
    if ret_j1 >= 0.5:
        return "Essai sans suite"
    return "Explorateurs sans retour" if median_rounds >= overall / 2 else "Décrocheurs immédiats"


def segment_users(users: pl.DataFrame, k: int = 4, seed: int = 42) -> pl.DataFrame:
    """K-means sur log(parties), J1 et J7 ; renvoie le profil de chaque persona.

    Segmentation descriptive : J1 et J7 sont à la fois variables d'entrée et
    résultats, elle ne prédit donc pas la rétention d'un nouvel arrivant.
    """
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(_features(users))
    profile = (
        users.with_columns(cluster=pl.Series(labels))
        .group_by("cluster")
        .agg(
            n=pl.len(),
            parties_medianes=pl.col("sum_gamerounds").median(),
            ret_j1=pl.col("retention_1").mean(),
            ret_j7=pl.col("retention_7").mean(),
        )
        .sort("ret_j7", "ret_j1", "parties_medianes", "n")
    )
    overall = users["sum_gamerounds"].median()
    names: list[str] = []
    for row in profile.iter_rows(named=True):
        name = _persona_name(row["ret_j1"], row["ret_j7"], row["parties_medianes"], overall)
        repeats = sum(n.split(" (")[0] == name for n in names)
        names.append(f"{name} ({repeats + 1})" if repeats else name)
    return profile.with_columns(persona=pl.Series(names), part=pl.col("n") / users.height).select(
        "persona", "n", "part", "parties_medianes", "ret_j1", "ret_j7"
    )
