"""Matrices de rétention et analyse de survie à partir du journal d'événements.

ATTENTION : dates, canal et activité hors J1/J7 sont SIMULÉS (voir event_generator).
"""

from __future__ import annotations

import duckdb
import pandas as pd
import polars as pl
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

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
