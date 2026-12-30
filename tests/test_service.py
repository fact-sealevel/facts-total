import numpy as np
import pytest
import xarray as xr
from facts_total.checks import Level
from facts_total.service import (
    item_tuple_to_list,
    load_and_check,
    total_and_write,
)
from hypothesis import given, strategies as st

from helpers import YEARS, write_component_dataset, write_layout

tuples_of_str = st.lists(
    st.text(alphabet=st.characters(whitelist_categories=("L", "N")), min_size=1),
    min_size=0,
    max_size=20,
).map(tuple)


@given(items=tuples_of_str)
def test_item_tuple_to_list_returns_list(items):
    """items arg from cli is a tuple of str. test that service fn correctly turns into list."""
    result = item_tuple_to_list(items)
    assert isinstance(result, list)
    assert result == list(items)


def test_load_and_check_returns_findings_without_raising(tmp_path):
    path1 = write_component_dataset(tmp_path / "five.nc", n_samples=5)
    path2 = write_component_dataset(tmp_path / "three.nc", n_samples=3)

    components, findings = load_and_check(
        (str(path1), str(path2)), pyear_start=2020, pyear_end=2160, pyear_step=10
    )

    assert len(components) == 2
    assert any(f.rule == "samples-match" and f.level is Level.ERROR for f in findings)


def test_load_and_check_records_absolute_paths(tmp_path, monkeypatch):
    # 0.2.1 recorded absolute paths, because open_mfdataset made them absolute.
    write_component_dataset(tmp_path / "file1.nc")
    monkeypatch.chdir(tmp_path)

    [component], _ = load_and_check(
        ("file1.nc",), pyear_start=2020, pyear_end=2160, pyear_step=10
    )

    assert component.path == str(tmp_path / "file1.nc")


def test_load_and_check_then_total_and_write_writes_total(tmp_path):
    """End to end: read two component files, total them and write the result."""
    kwargs = {"locations": (1, 2), "lat": [10.0, 20.0], "lon": [5.0, 6.0]}
    path1 = write_component_dataset(tmp_path / "file1.nc", value=1.0, **kwargs)
    path2 = write_component_dataset(tmp_path / "file2.nc", value=2.5, **kwargs)
    outpath = tmp_path / "total.nc"

    components, findings = load_and_check(
        (str(path1), str(path2)), pyear_start=2020, pyear_end=2160, pyear_step=10
    )
    assert not [f for f in findings if f.level is Level.ERROR]
    total_and_write(
        components,
        name="my_workflow",
        pyear_start=2020,
        pyear_end=2160,
        output_path=str(outpath),
    )

    with xr.open_dataset(outpath) as total:
        slc = total["sea_level_change"]
        assert slc.dims == ("samples", "years", "locations")
        np.testing.assert_array_equal(slc.values, 3.5)
        assert total["years"].values.tolist() == YEARS
        np.testing.assert_array_equal(total["lat"].values, [10.0, 20.0])
        np.testing.assert_array_equal(total["lon"].values, [5.0, 6.0])
        assert slc.attrs["units"] == "mm"
        assert slc.attrs["workflow_name"] == "my_workflow"
        assert str(path1) in total.attrs["source"]
        assert str(path2) in total.attrs["source"]


@pytest.mark.parametrize(
    "kind, kwargs",
    [
        ("relative", {"locations": (1, 2), "lat": [10.0, 20.0], "lon": [5.0, 6.0]}),
        ("global mean", {"locations": (-1,), "lat": [np.inf], "lon": [np.inf]}),
    ],
)
def test_written_total_has_only_the_global_attrs_facts_total_sets(
    tmp_path, kind, kwargs
):
    """End to end: the file written has facts-total's global attributes, not
    the first input's, and no 'Conventions'."""
    path1 = write_component_dataset(
        tmp_path / "file1.nc",
        attrs={
            "title": "Global mean sea-level contribution from EAIS",
            "Conventions": "CF-1.11",
            "comment": "Included Models: ...",
            "history": "created",
        },
        **kwargs,
    )
    path2 = write_component_dataset(
        tmp_path / "file2.nc", attrs={"scenario": "ssp245"}, **kwargs
    )
    outpath = tmp_path / "total.nc"

    components, findings = load_and_check(
        (str(path1), str(path2)), pyear_start=2020, pyear_end=2160, pyear_step=10
    )
    assert not [f for f in findings if f.level is Level.ERROR]
    total_and_write(
        components,
        name="my_workflow",
        pyear_start=2020,
        pyear_end=2160,
        output_path=str(outpath),
    )

    with xr.open_dataset(outpath) as total:
        assert set(total.attrs) == {"title", "source", "history", "scenario"}
        assert total.attrs["title"] == (
            f"Total {kind} sea-level change from 2 component files"
        )
        assert total.attrs["scenario"] == "ssp245"
        assert total.attrs["history"].splitlines()[1:] == [
            f"[{path1}] created",
            f"[{path1}] (no scenario recorded)",
            f"[{path1}] (no baseyear recorded)",
            f"[{path2}] (no history recorded)",
            f"[{path2}] (no baseyear recorded)",
        ]


def test_load_and_check_flags_new_gmsl_with_new_rsl(tmp_path):
    """Spec I5: GMSL and RSL files can't be totaled together."""
    path1 = write_layout(tmp_path / "gmsl.nc", "new_gmsl", 1.0)
    path2 = write_layout(tmp_path / "rsl.nc", "new_rsl", 1.0)

    _, findings = load_and_check(
        (str(path1), str(path2)), pyear_start=2020, pyear_end=2160, pyear_step=10
    )

    [found] = [f for f in findings if f.rule == "global-local-mix"]
    assert found.level is Level.ERROR
    assert "GMSL" in found.message and "RSL" in found.message


def test_load_and_check_returns_only_layout_findings_for_unknown_layout(tmp_path):
    """Spec I1: a file in no accepted layout stops the other checks."""
    odd = tmp_path / "odd.nc"
    xr.Dataset(
        {"sea_level_change": (("sample", "year", "scenario"), np.ones((3, 2, 2)))},
        coords={"sample": np.arange(3), "year": [2020, 2030]},
    ).to_netcdf(odd)
    other = write_component_dataset(tmp_path / "other.nc", n_samples=5)

    _, findings = load_and_check(
        (str(odd), str(other)), pyear_start=2020, pyear_end=2160, pyear_step=10
    )

    assert [f.rule for f in findings] == ["dataset-layout"]
    assert "odd.nc" in findings[0].message and "scenario" in findings[0].message
