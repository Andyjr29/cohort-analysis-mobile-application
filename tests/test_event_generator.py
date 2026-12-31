import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from event_generator import generate_events, load_cookie_cats, validate_users


@pytest.fixture(scope="module")
def users() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    n = 20_000
    r1 = rng.random(n) < 0.445
    r7 = rng.random(n) < np.where(r1, 0.35, 0.06)
    rounds = rng.geometric(1 / 50, n)
    rounds[~r1 & ~r7 & (rng.random(n) < 0.08)] = 0
    return pl.DataFrame(
        {
            "userid": np.arange(n),
            "version": rng.choice(["gate_30", "gate_40"], n),
            "sum_gamerounds": rounds,
            "retention_1": r1,
            "retention_7": r7,
        }
    )


@pytest.fixture(scope="module")
def events(users):
    return generate_events(users)


@pytest.mark.parametrize("day, column", [(1, "retention_1"), (7, "retention_7")])
def test_observed_retention_is_preserved(users, events, day, column):
    active = events.filter((pl.col("event") == "session") & (pl.col("day") == day))["userid"]
    expected = users.filter(pl.col(column))["userid"]
    assert set(active) == set(expected)


def test_rounds_are_conserved(users, events):
    totals = (
        events.filter(pl.col("event") == "session")
        .group_by("userid")
        .agg(pl.col("rounds").sum().alias("sum_gamerounds"))
        .sort("userid")
    )
    assert_frame_equal(totals, users.select("userid", "sum_gamerounds"), check_dtypes=False)


def test_one_install_per_user(users, events):
    installs = events.filter(pl.col("event") == "install")
    assert installs.height == installs["userid"].n_unique() == users.height


def test_churn_is_after_last_session(events):
    last = events.filter(pl.col("event") == "session").group_by("userid").agg(last=pl.max("day"))
    churn = events.filter(pl.col("event") == "churn").join(last, on="userid")
    assert (churn["day"] == churn["last"] + 1).all()
    assert churn["day"].max() <= 24


def test_retention_curve_is_plausible(users, events):
    curve = {
        d: events.filter((pl.col("event") == "session") & (pl.col("day") == d)).height
        / users.height
        for d in (2, 6, 8, 14, 30)
    }
    assert curve[2] > curve[6] > curve[14] > curve[30]
    assert 0.05 < curve[30] < 0.14


def test_reproducible(users, events):
    assert_frame_equal(events, generate_events(users))


def test_validation_rejects_duplicates(users):
    with pytest.raises(ValueError, match="dupliqués"):
        validate_users(pl.concat([users, users.head(1)]))


def test_load_cookie_cats(tmp_path, users):
    path = tmp_path / "cookie_cats.csv"
    users.write_csv(path)
    assert_frame_equal(load_cookie_cats(path), users, check_dtypes=False)
