"""Check the published tables and replay the fault injections in AI case 10."""

from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import pandas as pd
import pytest

import curves as c
import evidence as ev

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "delivery" / "results"
INPUTS = (ROOT / "market_c_user_level.parquet", ROOT / "markets_ab_reference_curves.parquet")


def test_maturity_and_signed_mean():
    """Ignore populated future fields, count day 30 itself, and retain zeros and losses."""
    users = pd.DataFrame({
        "user_id": list("abcd"), "segment": "test", "days_observed": [29, 30, 30, 31],
        "vtd_d30": [999, -9, 0, 3], "vtd_d40": [999] * 4,
    })
    obs = c.observations(users).set_index("horizon_days")
    assert obs.at[30, "ftd_count"] == 3 and obs.at[30, "observed_vtd"] == -2
    assert obs.at[40, "ftd_count"] == 0 and pd.isna(obs.at[40, "observed_vtd"])


@pytest.mark.parametrize("count,kind,expected", [
    (499, "observed", False), (500, "observed", True), (500, "extrapolated", False),
])
def test_reference_eligibility(count, kind, expected):
    """Only a supported observation qualifies, even when its value is negative."""
    row = SimpleNamespace(value_type=kind, ftd_count=count, vtd=-1)
    assert c.eligible(row) == expected


def test_published_matrices():
    """Without the extracts, check the decision grid and all seven matrices against it."""
    grid = pd.read_csv(RESULTS / "comparison.csv")
    assert grid.segment.nunique() == 8
    for _, group in grid.groupby("segment"):
        assert sorted(group.horizon_days) == list(c.HORIZONS)
    assert grid.supported.eq(grid.ftd_count.ge(500)).all()
    assert grid[["baseline_vtd", "recommended_vtd", "extended_ember_A",
                 "extended_ember_B"]].count().tolist() == [68, 50, 116, 116]
    ev.verify_exports(grid, RESULTS)


def test_reject_changed_csv(tmp_path):
    """Change one forecast in a temporary copy after confirming the clean copy passes."""
    for path in RESULTS.glob("*.csv"):
        copyfile(path, tmp_path / path.name)
    grid = pd.read_csv(tmp_path / "comparison.csv")
    ev.verify_exports(grid, tmp_path)
    path = tmp_path / "recommended_vtd.csv"
    matrix = pd.read_csv(path, index_col="segment")
    matrix.loc["segment_dune", "D360"] += 1
    matrix.to_csv(path)
    with pytest.raises(AssertionError, match=r"recommended_vtd\.csv"):
        ev.verify_exports(grid, tmp_path)


@pytest.fixture(scope="module")
def rebuilt():
    """Skip only source-dependent checks when both private extracts are absent."""
    if not any(path.exists() for path in INPUTS):
        pytest.skip("Place both supplied Parquet files at the repository root to rebuild.")
    users, ab = c.load_inputs()
    grid = c.build(users, ab)
    ev.verify(grid, users, ab)
    return grid, users, ab


def test_rebuild_matches_exports(rebuilt):
    """Check the full decision table and seven matrices against a fresh calculation."""
    grid, _, _ = rebuilt
    ev.verify_exports(grid, RESULTS)


@pytest.mark.parametrize("name,day,fields", [
    ("dune", 210, ["ftd_count"]),
    ("dune", 240, ["recommended_vtd"]),
    ("aurora", 360, ["baseline_vtd"]),
    ("borealis", 180, ["extended_vtd", "extended_ember_A", "extended_ember_B"]),
    ("ember", 360, ["extended_ember_B", "extended_plan_B"]),
    ("aurora", 360, ["bridge_factor_vtd"]),
    ("cobalt", 210, ["extended_plan_A"]),
])
def test_reject_calculation_fault(rebuilt, name, day, fields):
    """The verifier must identify the exact field and position changed by one unit."""
    grid, users, ab = rebuilt
    changed = grid.copy()
    mask = changed.segment.eq("segment_" + name) & changed.horizon_days.eq(day)
    assert mask.sum() == 1
    changed.loc[mask, fields] += 1
    with pytest.raises(AssertionError) as error:
        ev.verify(changed, users, ab)
    assert f"segment_{name} D{day}" in str(error.value)
    assert fields[0] in str(error.value)
