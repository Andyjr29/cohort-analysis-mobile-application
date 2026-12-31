"""Chargement de Cookie Cats et génération d'événements datés SIMULÉS.

Observé (Cookie Cats) : version, sum_gamerounds, retention_1, retention_7.
Simulé (ce module)    : dates, autres jours d'activité, canal, achats, churn.

Les résultats tirés des variables simulées illustrent la méthode et ne doivent
pas fonder une décision produit.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

EXPECTED_COLUMNS = ["userid", "version", "sum_gamerounds", "retention_1", "retention_7"]
VERSIONS = {"gate_30", "gate_40"}
HORIZON = 30  # jours suivis après l'installation (J0 = installation)
ROUNDS_WINDOW = 14  # sum_gamerounds porte sur les 14 premiers jours
CHURN_GAP = 7  # inactivité (jours) à partir de laquelle on déclare le churn
CHANNELS = {"organic": 0.55, "paid_social": 0.25, "cross_promo": 0.12, "influencer": 0.08}


def load_cookie_cats(path: str | Path) -> pl.DataFrame:
    """Lit le CSV, vérifie le schéma et l'intégrité, renvoie un DataFrame typé."""
    df = pl.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    df = df.select(EXPECTED_COLUMNS).with_columns(
        pl.col("retention_1", "retention_7").cast(pl.Boolean, strict=True)
    )
    validate_users(df)
    return df


def validate_users(df: pl.DataFrame) -> None:
    """Lève ValueError si une règle d'intégrité est violée."""
    if df.null_count().sum_horizontal().item() > 0:
        raise ValueError("Valeurs manquantes détectées")
    if df["userid"].n_unique() != df.height:
        raise ValueError("userid dupliqués")
    if not set(df["version"].unique().to_list()) <= VERSIONS:
        raise ValueError("Valeur de version inattendue")
    if df["sum_gamerounds"].min() < 0:
        raise ValueError("sum_gamerounds négatif")


def _simulate_activity(df: pl.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Matrice booléenne (utilisateurs x J0..J30).

    J1 et J7 recopient exactement l'observé. Les autres jours suivent une courbe
    en loi de puissance ajustée sur les taux J1 et J7, plus élevée pour les
    utilisateurs présents à J7.
    """
    r1 = df["retention_1"].to_numpy()
    r7 = df["retention_7"].to_numpy()
    rounds = df["sum_gamerounds"].to_numpy()
    n = df.height

    p1 = float(np.clip(r1.mean(), 0.01, 0.99))
    p7 = float(np.clip(r7.mean(), 0.005, p1 * 0.99))
    decay = np.log(p1 / p7) / np.log(7)

    active = np.zeros((n, HORIZON + 1), dtype=bool)
    active[:, 0] = True
    never_played = (rounds == 0) & ~r1 & ~r7

    for day in range(2, HORIZON + 1):
        target = p1 * day**-decay
        lift = 2.0 if day < 7 else 3.0
        p_retained = min(lift * target, 0.95)
        p_other = float(np.clip((target - p7 * p_retained) / (1 - p7), 0.0, 1.0))
        proba = np.where(r7, p_retained, p_other)
        active[:, day] = (rng.random(n) < proba) & ~never_played

    active[:, 1] = r1
    active[:, 7] = r7
    return active


def generate_events(
    df: pl.DataFrame,
    seed: int = 42,
    start: date = date(2026, 1, 1),
    install_days: int = 60,
    purchase_rate: float = 0.03,
) -> pl.DataFrame:
    """Journal d'événements install / session / purchase / churn.

    - Les parties observées sont réparties sur les jours actifs de J0 à J13
      (leur somme par utilisateur est conservée).
    - `rounds` est nul (inconnu) pour les sessions à partir de J14.
    - `purchase_rate` est une HYPOTHÈSE, tirée indépendamment de la version.
    - Un utilisateur encore actif après J23 est censuré (pas d'événement churn).
    """
    validate_users(df)
    rng = np.random.default_rng(seed)
    n = df.height
    active = _simulate_activity(df, rng)

    # Répartition des parties sur les jours actifs de la fenêtre observée
    mask = active[:, :ROUNDS_WINDOW].astype(float)
    weights = mask * rng.gamma(2.0, 1.0, size=mask.shape)
    weights /= weights.sum(axis=1, keepdims=True)
    split = rng.multinomial(df["sum_gamerounds"].to_numpy(), weights)

    rounds = np.full(active.shape, -1, dtype=np.int64)  # -1 = inconnu
    rounds[:, :ROUNDS_WINDOW] = split

    user_idx, day_idx = np.nonzero(active)

    last_day = HORIZON - np.argmax(active[:, ::-1], axis=1)
    churned = np.flatnonzero(last_day <= HORIZON - CHURN_GAP)
    buyers = np.flatnonzero(rng.random(n) < purchase_rate)
    buy_day = np.array([rng.choice(np.flatnonzero(active[i])) for i in buyers], dtype=np.int64)

    def block(idx: np.ndarray, days: np.ndarray, kind: str, values=None) -> pl.DataFrame:
        values = np.full(len(idx), -1, dtype=np.int64) if values is None else values
        return pl.DataFrame(
            {"row": idx, "day": days, "rounds": values},
            schema={"row": pl.Int64, "day": pl.Int64, "rounds": pl.Int64},
        ).with_columns(event=pl.lit(kind))

    events = pl.concat(
        [
            block(np.arange(n), np.zeros(n, dtype=np.int64), "install"),
            block(user_idx, day_idx, "session", rounds[user_idx, day_idx]),
            block(buyers, buy_day, "purchase"),
            block(churned, last_day[churned] + 1, "churn"),
        ]
    )

    users = df.select("userid", "version").with_columns(
        row=pl.int_range(pl.len(), dtype=pl.Int64),
        channel=pl.Series(rng.choice(list(CHANNELS), size=n, p=list(CHANNELS.values()))),
        install_date=pl.Series(
            [start + timedelta(days=int(d)) for d in rng.integers(0, install_days, size=n)],
            dtype=pl.Date,
        ),
    )

    return (
        events.join(users, on="row", how="left")
        .with_columns(
            event_date=pl.col("install_date") + pl.duration(days=pl.col("day")),
            rounds=pl.when(pl.col("rounds") >= 0).then(pl.col("rounds")),
        )
        .select(
            "userid",
            "version",
            "channel",
            "install_date",
            "event_date",
            "day",
            "event",
            "rounds",
        )
        .sort("userid", "day", "event")
    )
