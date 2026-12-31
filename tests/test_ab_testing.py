import numpy as np
import polars as pl
import pytest
from scipy.stats import chi2_contingency

from ab_testing import (
    analyze_gamerounds,
    analyze_retention,
    bootstrap_proportions,
    holm,
    proportion_test,
    srm_pvalue,
    srm_worst_case,
)


@pytest.fixture
def users() -> pl.DataFrame:
    n = 2_000
    rounds = np.tile(np.arange(100), 20)
    rounds[0] = 50_000
    return pl.DataFrame(
        {
            "version": ["gate_30", "gate_40"] * (n // 2),
            "sum_gamerounds": rounds,
            "retention_1": np.arange(n) % 3 == 0,
            "retention_7": np.arange(n) % 5 == 0,
        }
    )


def test_z_test_matches_chi2():
    res = proportion_test(200, 1000, 150, 1000)
    chi2 = chi2_contingency([[200, 800], [150, 850]], correction=False)
    assert res["p_value"] == pytest.approx(chi2.pvalue)
    assert res["diff"] == pytest.approx(-0.05)
    assert res["ci_low"] < res["diff"] < res["ci_high"]


def test_bootstrap_agrees_with_wald():
    res = proportion_test(2000, 10_000, 1800, 10_000)
    _, boot = bootstrap_proportions(2000, 10_000, 1800, 10_000)
    assert boot["boot_low"] == pytest.approx(res["ci_low"], abs=0.002)
    assert boot["boot_high"] == pytest.approx(res["ci_high"], abs=0.002)


def test_holm():
    assert holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert holm([0.03, 0.04]) == pytest.approx([0.06, 0.06])


def test_srm():
    assert srm_pvalue(5000, 5000) == pytest.approx(1.0)
    assert srm_pvalue(44_700, 45_489) == pytest.approx(0.0086, abs=0.0002)


def test_retention_table_order(users):
    assert analyze_retention(users, n_boot=500)["metric"].to_list() == [
        "retention_7",
        "retention_1",
    ]


def test_worst_case_adds_only_missing_users(users):
    assert srm_worst_case(users)["missing_users"] == 0


def test_outlier_treatment(users):
    res = analyze_gamerounds(users, n_boot=500)
    means = dict(zip(res["means"]["traitement"], res["means"]["diff"], strict=True))
    assert abs(means["brut"]) > 40
    assert abs(means["plafonne"]) < 2
    assert -1 <= res["cliffs_delta"] <= 1
