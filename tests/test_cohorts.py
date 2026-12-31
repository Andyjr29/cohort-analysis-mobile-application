import polars as pl
import pytest

from cohorts import (
    CENSOR_DAY,
    _persona_name,
    fit_cox,
    kaplan_meier,
    logrank_pvalue,
    retention_matrix,
    segment_users,
    silhouette_by_k,
    survival_table,
)
from event_generator import generate_events


@pytest.fixture(scope="module")
def tiny() -> pl.DataFrame:
    rows = [
        (1, "install", 0),
        (1, "session", 0),
        (1, "session", 1),
        (1, "churn", 2),
        (2, "install", 0),
        (2, "session", 0),
        (2, "session", 25),
    ]
    return pl.DataFrame(rows, schema=["userid", "event", "day"], orient="row").with_columns(
        version=pl.lit("gate_30"),
        channel=pl.lit("organic"),
        install_date=pl.date(2026, 1, 5),
    )


@pytest.fixture(scope="module")
def events() -> pl.DataFrame:
    n = 4_000
    users = pl.DataFrame(
        {
            "userid": range(n),
            "version": ["gate_30", "gate_40"] * (n // 2),
            "sum_gamerounds": [20] * n,
            "retention_1": [i % 5 < 2 for i in range(n)],
            "retention_7": [i % 11 < 2 for i in range(n)],
        }
    )
    return generate_events(users)


def test_matrix_values(tiny):
    matrix = retention_matrix(tiny)
    assert matrix["size"].to_list() == [2]
    assert matrix["0"].item() == 1.0
    assert matrix["1"].item() == 0.5


def test_survival_censoring(tiny):
    surv = survival_table(tiny)
    assert surv["duration"].to_list() == [2, CENSOR_DAY]
    assert surv["churned"].to_list() == [1, 0]


def test_cohort_sizes_sum_to_users(events):
    for by in ("semaine", "canal", "version"):
        assert retention_matrix(events, by)["size"].sum() == 4_000


def test_survival_models(events):
    surv = survival_table(events)
    curves = kaplan_meier(surv, "version")
    assert set(curves) == {"gate_30", "gate_40"}
    assert all(c.survival_function_.iloc[:, 0].is_monotonic_decreasing for c in curves.values())
    assert 0 <= logrank_pvalue(surv, "version") <= 1
    assert "gate_40" in fit_cox(surv).summary.index


@pytest.mark.parametrize("k", [3, 4])
def test_personas(k):
    n = 1_200
    users = pl.DataFrame(
        {
            "sum_gamerounds": [(i % 4) ** 3 * 10 + i % 7 for i in range(n)],
            "retention_1": [i % 4 >= 1 for i in range(n)],
            "retention_7": [i % 4 >= 2 for i in range(n)],
        }
    )
    personas = segment_users(users, k)
    assert personas.height == k
    assert personas["n"].sum() == n
    assert personas["persona"].n_unique() == k
    assert silhouette_by_k(users, (k,))["silhouette"].item() > 0


@pytest.mark.parametrize(
    "profile, name",
    [
        ((0.0, 0.0, 15), "Explorateurs sans retour"),
        ((0.003, 0.006, 2), "Décrocheurs immédiats"),
        ((1.0, 0.0, 33), "Essai sans suite"),
        ((0.793, 1.0, 109), "Fidèles engagés"),
    ],
)
def test_persona_names(profile, name):
    assert _persona_name(*profile, overall=16) == name
