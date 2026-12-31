"""Test A/B Cookie Cats : gate_30 (contrôle) contre gate_40 (variante).

Toutes les différences sont exprimées en gate_40 - gate_30.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import chisquare, mannwhitneyu, norm

CONTROL, TREATMENT = "gate_30", "gate_40"
METRICS = ("retention_7", "retention_1")  # métrique principale en premier


def srm_pvalue(n_control: int, n_treatment: int) -> float:
    """Test du chi2 de conformité à une répartition 50/50."""
    return float(chisquare([n_control, n_treatment]).pvalue)


def proportion_test(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    """Test z bilatéral, IC de Wald de la différence et taille d'effet (h de Cohen)."""
    p_c, p_t = x_c / n_c, x_t / n_t
    diff = p_t - p_c
    pooled = (x_c + x_t) / (n_c + n_t)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_crit = norm.ppf(1 - alpha / 2)
    return {
        "rate_control": p_c,
        "rate_treatment": p_t,
        "diff": diff,
        "relative_diff": diff / p_c,
        "z": float(diff / se_pooled),
        "p_value": float(2 * norm.sf(abs(diff / se_pooled))),
        "ci_low": float(diff - z_crit * se),
        "ci_high": float(diff + z_crit * se),
        "cohen_h": float(2 * np.arcsin(np.sqrt(p_t)) - 2 * np.arcsin(np.sqrt(p_c))),
    }


def bootstrap_proportions(
    x_c: int, n_c: int, x_t: int, n_t: int, n_boot: int = 20_000, seed: int = 42
) -> tuple[np.ndarray, dict]:
    """Bootstrap de la différence de taux.

    Pour une variable binaire, rééchantillonner les utilisateurs avec remise
    revient à tirer le nombre de succès dans une loi binomiale.
    """
    rng = np.random.default_rng(seed)
    diffs = rng.binomial(n_t, x_t / n_t, n_boot) / n_t - rng.binomial(n_c, x_c / n_c, n_boot) / n_c
    low, high = np.quantile(diffs, [0.025, 0.975])
    summary = {
        "boot_low": float(low),
        "boot_high": float(high),
        "share_treatment_better": float((diffs > 0).mean()),
    }
    return diffs, summary


def holm(p_values: list[float]) -> list[float]:
    """p-values ajustées de Holm-Bonferroni, dans l'ordre d'entrée."""
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.maximum.accumulate([(m - rank) * p_values[i] for rank, i in enumerate(order)])
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out.tolist()


def _counts(df: pl.DataFrame, metric: str) -> tuple[int, int, int, int]:
    agg = {
        row["version"]: (row["x"], row["n"])
        for row in df.group_by("version")
        .agg(x=pl.col(metric).sum(), n=pl.len())
        .iter_rows(named=True)
    }
    return (*agg[CONTROL], *agg[TREATMENT])


def analyze_retention(df: pl.DataFrame, n_boot: int = 20_000, seed: int = 42) -> pl.DataFrame:
    """Test z, bootstrap et correction de Holm pour J7 puis J1."""
    rows = []
    for metric in METRICS:
        counts = _counts(df, metric)
        _, boot = bootstrap_proportions(*counts, n_boot=n_boot, seed=seed)
        rows.append({"metric": metric, **proportion_test(*counts), **boot})
    adjusted = holm([r["p_value"] for r in rows])
    return pl.DataFrame(rows).with_columns(p_holm=pl.Series(adjusted))


def srm_worst_case(df: pl.DataFrame, metric: str = "retention_7") -> dict:
    """Stress test du SRM : ajoute à gate_30 les utilisateurs « manquants », tous non retenus.

    C'est le cas le plus défavorable à la conclusion « gate_30 fait mieux ».
    """
    x_c, n_c, x_t, n_t = _counts(df, metric)
    missing = max(n_t - n_c, 0)
    return {"missing_users": missing, **proportion_test(x_c, n_c + missing, x_t, n_t)}


def minimum_detectable_effect(
    rate: float, n_c: int, n_t: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Plus petit écart absolu détectable avec la puissance demandée."""
    se = np.sqrt(rate * (1 - rate) * (1 / n_c + 1 / n_t))
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se)


def _bootstrap_mean_diff(
    control: np.ndarray, treatment: np.ndarray, n_boot: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    # Rééchantillonnage multinomial sur les valeurs distinctes : exact et rapide
    groups = [np.unique(a, return_counts=True) for a in (control, treatment)]
    means = [
        rng.multinomial(counts.sum(), counts / counts.sum(), size=n_boot) @ values / counts.sum()
        for values, counts in groups
    ]
    diffs = means[1] - means[0]
    low, high = np.quantile(diffs, [0.025, 0.975])
    return float(low), float(high)


def analyze_gamerounds(
    df: pl.DataFrame, cap_quantile: float = 0.999, n_boot: int = 5_000, seed: int = 42
) -> dict:
    """Compare sum_gamerounds avec trois traitements des outliers.

    - brut ;
    - sans la valeur maximale (un seul compte) ;
    - plafonné au quantile `cap_quantile`, seuil commun aux deux groupes.

    Le test de Mann-Whitney porte sur les rangs : il est peu sensible aux extrêmes.
    """
    cap = float(np.quantile(df["sum_gamerounds"].to_numpy(), cap_quantile))
    top = df["sum_gamerounds"].max()
    variants = {
        "brut": df,
        "sans_maximum": df.filter(pl.col("sum_gamerounds") < top),
        "plafonne": df.with_columns(pl.col("sum_gamerounds").clip(upper_bound=int(cap))),
    }
    table = []
    for name, data in variants.items():
        control, treatment = (
            data.filter(pl.col("version") == v)["sum_gamerounds"].to_numpy()
            for v in (CONTROL, TREATMENT)
        )
        low, high = _bootstrap_mean_diff(control, treatment, n_boot, seed)
        table.append(
            {
                "traitement": name,
                "moyenne_gate_30": control.mean(),
                "moyenne_gate_40": treatment.mean(),
                "diff": treatment.mean() - control.mean(),
                "boot_low": low,
                "boot_high": high,
            }
        )

    control, treatment = (
        df.filter(pl.col("version") == v)["sum_gamerounds"].to_numpy() for v in (CONTROL, TREATMENT)
    )
    u = mannwhitneyu(treatment, control, alternative="two-sided")
    return {
        "cap": cap,
        "means": pl.DataFrame(table),
        "mannwhitney_p": float(u.pvalue),
        "cliffs_delta": float(2 * u.statistic / (len(treatment) * len(control)) - 1),
    }
