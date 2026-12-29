import logging

import numpy as np
import pytest
import xarray as xr

from facts_total.core import (
    CANONICAL_COORD_ORDER,
    WorkflowTotalerError,
    combine_components,
    format_projections,
    normalize_slc_dim_order,
    select_common_coords,
    total_projections,
)

from facts_total.service import get_projections

from helpers import YEARS, make_component, write_component_dataset


def select(components, pyear_start=2020, pyear_end=2160):
    return select_common_coords(list(components), pyear_start, pyear_end)


def total(components, pyear_start=2020, pyear_end=2160):
    """Selects, combines, formats and totals in-memory components."""
    combined = combine_components(select(components, pyear_start, pyear_end))
    return total_projections(format_projections(combined), "wf")


def make_dataset(dim_order):
    """Helper function to create minimal dataset"""

    sizes = {"samples": 100, "years": 15, "locations": 1}
    shape = [sizes[d] for d in dim_order]
    return xr.Dataset(
        {"sea_level_change": xr.DataArray(np.ones(shape), dims=dim_order)},
        coords={
            "samples": np.arange(100),
            "years": np.arange(2020, 2161, 10),
            "locations": np.array([12]),
        },
    )


def make_projections_dataset(dim_order, n_files=2):
    """Helper function to create a minimal dataset resembling the combined
    output of get_projections, suitable as input to format_projections"""

    sizes = {"samples": 100, "years": 15, "locations": 1, "file": n_files}
    shape = [sizes[d] for d in dim_order]
    # Every file has the same lat/lon, as real inputs must (get_projections
    # checks this for local files).
    lat_values = np.tile(np.arange(sizes["locations"], dtype=float), (n_files, 1))
    lon_values = lat_values + 100
    return xr.Dataset(
        {
            "sea_level_change": xr.DataArray(np.ones(shape), dims=dim_order),
            "lat": xr.DataArray(lat_values, dims=("file", "locations")),
            "lon": xr.DataArray(lon_values, dims=("file", "locations")),
        },
        coords={
            "samples": np.arange(sizes["samples"]),
            "years": np.arange(2020, 2161, 10),
            "locations": np.array([12]),
            "file": [f"file{i}.nc" for i in range(n_files)],
        },
    )


def test_normalize_dim_order_nonstandard():
    ds = make_dataset(("years", "locations", "samples"))
    # Copy before the call: normalize_slc_dim_order changes ds in place.
    expected = ds["sea_level_change"].transpose("samples", "years", "locations").copy()

    result = normalize_slc_dim_order(ds)

    assert result["sea_level_change"].dims == ("samples", "years", "locations")
    np.testing.assert_array_equal(result["sea_level_change"].values, expected.values)


def test_normalize_dim_order_already_canonical():
    ds = make_dataset(("samples", "years", "locations"))
    result = normalize_slc_dim_order(ds)
    assert result["sea_level_change"].dims == ("samples", "years", "locations")


def test_format_projections_returns_ds_with_correct_dim_order():
    ds = make_projections_dataset(("file", "years", "samples", "locations"))
    result = format_projections(ds)
    dims = tuple(
        d for d in result["sea_level_change"].dims if d in CANONICAL_COORD_ORDER
    )
    assert dims == CANONICAL_COORD_ORDER


def test_format_projections_detaches_lat_lon_from_file_dim():
    ds = make_projections_dataset(("file", "years", "samples", "locations"))
    result = format_projections(ds)
    assert result["lat"].dims == ("locations",)
    assert result["lon"].dims == ("locations",)
    np.testing.assert_array_equal(result["lat"].values, ds["lat"].isel(file=0).values)
    np.testing.assert_array_equal(result["lon"].values, ds["lon"].isel(file=0).values)


def test_format_projections_casts_lat_lon_to_float32():
    ds = make_projections_dataset(("file", "years", "samples", "locations"))
    result = format_projections(ds)
    assert result["lat"].dtype == np.float32
    assert result["lon"].dtype == np.float32


def test_format_projections_sets_source_attr_with_filenames():
    ds = make_projections_dataset(("file", "years", "samples", "locations"))
    result = format_projections(ds)
    assert "file0.nc,file1.nc" in result.attrs["source"]


def test_total_projections_sums_over_file_dim():
    ds = make_projections_dataset(("file", "years", "samples", "locations"))
    formatted = format_projections(ds)
    result = total_projections(formatted, workflow_name="test_workflow")

    assert "file" not in result.dims
    # Two files of ones.
    np.testing.assert_array_equal(result["sea_level_change"].values, 2.0)


def test_total_projections_sets_sea_level_change_attrs():
    ds = make_projections_dataset(("file", "years", "samples", "locations"))
    formatted = format_projections(ds)
    result = total_projections(formatted, workflow_name="my_workflow")

    attrs = result["sea_level_change"].attrs
    assert attrs["units"] == "mm"
    assert attrs["workflow_name"] == "my_workflow"
    assert np.isnan(attrs["missing_value"])


def test_total_projections_preserves_top_level_attrs():
    ds = make_projections_dataset(("file", "years", "samples", "locations"))
    formatted = format_projections(ds)
    result = total_projections(formatted, workflow_name="my_workflow")

    assert result.attrs["source"] == formatted.attrs["source"]


# --- Selecting and combining ------------------------------------------------


def test_combine_components_combines_along_file_dim():
    result = combine_components(
        [make_component("file1.nc"), make_component("file2.nc")]
    )

    assert result.sizes["file"] == 2
    assert result["file"].values.tolist() == ["file1.nc", "file2.nc"]


def test_select_subsets_to_pyear_range():
    [component] = select([make_component(years=list(range(2010, 2171, 10)))])
    assert component.ds["years"].values.tolist() == YEARS


def test_select_keeps_uneven_years_in_range():
    [component] = select([make_component(years=[2020, 2030, 2050])], pyear_end=2050)
    assert component.ds["years"].values.tolist() == [2020, 2030, 2050]


def test_select_normalizes_dim_order():
    [component] = select([make_component(dim_order=("locations", "years", "samples"))])
    assert component.ds["sea_level_change"].dims == CANONICAL_COORD_ORDER


def test_select_keeps_common_years_when_year_steps_differ():
    components = [
        make_component("a.nc"),
        make_component("b.nc", years=list(range(2020, 2161, 5))),
    ]

    for component in select(components):
        assert component.ds["years"].values.tolist() == YEARS


# --- Totals -------------------------------------------------------------------


def test_total_of_matching_files_is_correct():
    kwargs = dict(locations=(1, 2), lat=[10.0, 20.0], lon=[5.0, 6.0])
    components = [
        make_component("a.nc", value=1.0, **kwargs),
        make_component("b.nc", value=2.5, **kwargs),
    ]

    result = total(components)

    assert result["sea_level_change"].dims == CANONICAL_COORD_ORDER
    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)
    np.testing.assert_array_equal(result["lat"].values, [10.0, 20.0])


def test_total_covers_only_common_years():
    kwargs = dict(lat=[10.0], lon=[5.0])
    components = [
        make_component("a.nc", **kwargs),
        make_component("b.nc", years=YEARS[:-1], **kwargs),
    ]

    result = total(components)

    assert result["years"].values.tolist() == YEARS[:-1]
    np.testing.assert_array_equal(result["sea_level_change"].values, 2.0)


def test_total_covers_only_common_locations():
    components = [
        make_component("a.nc", locations=(1, 2), lat=[10, 20], lon=[5, 6]),
        make_component("b.nc", locations=(3, 1), lat=[30, 10], lon=[7, 5]),
    ]

    result = total(components)

    assert result["locations"].values.tolist() == [1]
    np.testing.assert_array_equal(result["lat"].values, [10.0])
    np.testing.assert_array_equal(result["sea_level_change"].values, 2.0)


def test_total_uses_first_files_lat_lon_when_they_differ():
    components = [
        make_component("a.nc", lat=[10.0], lon=[5.0]),
        make_component("b.nc", lat=[11.0], lon=[6.0]),
    ]

    result = total(components)

    np.testing.assert_array_equal(result["lat"].values, [10.0])
    np.testing.assert_array_equal(result["lon"].values, [5.0])


def test_global_files_using_minus_one_and_inf_total_together():
    kwargs = dict(lat=[np.inf], lon=[np.inf])
    components = [
        make_component("a.nc", locations=(-1,), value=1.0, **kwargs),
        make_component("b.nc", locations=(np.inf,), value=2.5, **kwargs),
    ]

    result = total(components)

    assert result["locations"].values.tolist() == [-1]
    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)


def test_global_files_with_different_lat_are_combined():
    kwargs = dict(locations=(-1,), lon=[0.0])
    components = [
        make_component("a.nc", lat=[np.inf], **kwargs),
        make_component("b.nc", lat=[0.0], **kwargs),
    ]

    assert combine_components(select(components)).sizes["file"] == 2


# --- get_projections: reading, checking and combining files ------------------
# These are the file-based tests from before checks moved to checks.py, kept
# unchanged to show that get_projections behaves as it did.


def get(paths, pyear_start=2020, pyear_end=2160, pyear_step=10):
    """Calls get_projections with the pyear range matching YEARS by default."""
    return get_projections(
        paths_list=[str(p) for p in paths],
        pyear_start=pyear_start,
        pyear_end=pyear_end,
        pyear_step=pyear_step,
    )


def test_get_projections_combines_multiple_files_along_file_dim(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS)
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS)

    result = get([path1, path2])

    assert result.sizes["file"] == 2
    assert result["file"].values.tolist() == [str(path1), str(path2)]


def test_get_projections_subsets_years_when_range_mismatches_pyear_bounds(
    tmp_path, caplog
):
    path = write_component_dataset(tmp_path / "file1.nc", list(range(2010, 2171, 10)))

    with caplog.at_level(logging.WARNING):
        result = get([path])

    assert result["years"].min().item() == 2020
    assert result["years"].max().item() == 2160
    assert any("does not match" in record.message for record in caplog.records)


def test_get_projections_warns_on_nonuniform_step_within_file(tmp_path, caplog):
    path = write_component_dataset(tmp_path / "file1.nc", [2020, 2030, 2050])

    with caplog.at_level(logging.WARNING):
        result = get([path], pyear_end=2050)

    assert result["years"].values.tolist() == [2020, 2030, 2050]
    assert any("not uniform" in r.getMessage() for r in caplog.records)


def test_get_projections_normalizes_dim_order_per_file(tmp_path):
    path = write_component_dataset(
        tmp_path / "file1.nc", YEARS, dim_order=("locations", "years", "samples")
    )

    result = get([path])

    dims = tuple(
        d for d in result["sea_level_change"].dims if d in CANONICAL_COORD_ORDER
    )
    assert dims == CANONICAL_COORD_ORDER


# --- Checks that files belong together ------------------------------------


def test_get_projections_raises_on_mismatched_samples(tmp_path):
    # Previously gave [2, 2, 2, 1, 1] along samples without an error.
    path1 = write_component_dataset(tmp_path / "five.nc", YEARS, n_samples=5)
    path2 = write_component_dataset(tmp_path / "three.nc", YEARS, n_samples=3)

    with pytest.raises(WorkflowTotalerError, match="'samples' differs") as err:
        get([path1, path2])
    assert "five.nc" in str(err.value) and "three.nc" in str(err.value)


def test_get_projections_totals_common_years_and_warns_when_years_differ(
    tmp_path, caplog
):
    kwargs = dict(lat=[10.0], lon=[5.0])
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, **kwargs)
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS[:-1], **kwargs)

    with caplog.at_level(logging.WARNING):
        result = total_projections(format_projections(get([path1, path2])), "wf")

    assert result["years"].values.tolist() == YEARS[:-1]
    np.testing.assert_array_equal(result["sea_level_change"].values, 2.0)
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "Years differ" in m and "file1.nc" in m and "file2.nc" in m for m in messages
    )


def test_get_projections_raises_when_files_have_no_years_in_common(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", [2020, 2030])
    path2 = write_component_dataset(tmp_path / "file2.nc", [2040, 2050])

    with pytest.raises(WorkflowTotalerError, match="no years in common"):
        get([path1, path2], pyear_end=2050)


def test_get_projections_accepts_years_that_match_after_subsetting(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS)
    path2 = write_component_dataset(tmp_path / "file2.nc", list(range(2010, 2171, 10)))

    result = get([path1, path2])
    assert result["years"].values.tolist() == YEARS


def test_get_projections_totals_common_locations_and_warns_when_they_differ(
    tmp_path, caplog
):
    path1 = write_component_dataset(
        tmp_path / "file1.nc", YEARS, locations=(1, 2), lat=[10, 20], lon=[5, 6]
    )
    path2 = write_component_dataset(
        tmp_path / "file2.nc", YEARS, locations=(3, 1), lat=[30, 10], lon=[7, 5]
    )

    with caplog.at_level(logging.WARNING):
        result = total_projections(format_projections(get([path1, path2])), "wf")

    assert result["locations"].values.tolist() == [1]
    np.testing.assert_array_equal(result["lat"].values, [10.0])
    np.testing.assert_array_equal(result["sea_level_change"].values, 2.0)
    assert any("Locations differ" in r.getMessage() for r in caplog.records)


def test_get_projections_raises_when_files_have_no_locations_in_common(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, locations=(1,))
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, locations=(2,))

    with pytest.raises(WorkflowTotalerError, match="no locations in common"):
        get([path1, path2])


def test_get_projections_raises_on_global_and_local_mixed(tmp_path):
    path1 = write_component_dataset(tmp_path / "global.nc", YEARS, locations=(-1,))
    path2 = write_component_dataset(tmp_path / "local.nc", YEARS, locations=(12,))

    with pytest.raises(WorkflowTotalerError, match="Global .* and local") as err:
        get([path1, path2])
    assert "global.nc" in str(err.value) and "local.nc" in str(err.value)


@pytest.mark.parametrize("coord", ["lat", "lon"])
def test_get_projections_warns_on_mismatched_lat_lon_for_local_files(
    tmp_path, caplog, coord
):
    coords1 = {"lat": [10.0], "lon": [5.0]}
    coords2 = {**coords1, coord: [coords1[coord][0] + 1]}
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, **coords1)
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, **coords2)

    with caplog.at_level(logging.WARNING):
        result = format_projections(get([path1, path2]))

    np.testing.assert_array_equal(result[coord].values, coords1[coord])
    assert any(f"'{coord}' differs" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("placeholder", [-1, np.inf])
def test_get_projections_raises_on_global_and_local_mixed_for_either_placeholder(
    tmp_path, placeholder
):
    path1 = write_component_dataset(
        tmp_path / "global.nc", YEARS, locations=(placeholder,)
    )
    path2 = write_component_dataset(tmp_path / "local.nc", YEARS, locations=(12,))

    with pytest.raises(WorkflowTotalerError, match="Global .* and local"):
        get([path1, path2])


def test_global_files_from_disk_using_minus_one_and_inf_total_together(tmp_path):
    kwargs = dict(lat=[np.inf], lon=[np.inf])
    path1 = write_component_dataset(
        tmp_path / "file1.nc", YEARS, locations=(-1,), value=1.0, **kwargs
    )
    path2 = write_component_dataset(
        tmp_path / "file2.nc", YEARS, locations=(np.inf,), value=2.5, **kwargs
    )

    result = total_projections(format_projections(get([path1, path2])), "wf")

    assert result["locations"].values.tolist() == [-1]
    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)


def test_get_projections_ignores_lat_lon_for_global_files(tmp_path):
    kwargs = dict(locations=(-1,), lon=[0.0])
    path1 = write_component_dataset(
        tmp_path / "file1.nc", YEARS, lat=[np.inf], **kwargs
    )
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, lat=[0.0], **kwargs)

    result = get([path1, path2])
    assert result.sizes["file"] == 2


def test_get_projections_warns_on_units_other_than_mm(tmp_path, caplog):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, units="mm")
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, units="m")

    with caplog.at_level(logging.WARNING):
        result = get([path1, path2])

    assert result.sizes["file"] == 2
    messages = [r.getMessage() for r in caplog.records]
    assert any("units 'm'" in m and "file2.nc" in m for m in messages)


def test_get_projections_doesnt_warn_on_mm_or_missing_units(tmp_path, caplog):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, units="mm")
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS)

    with caplog.at_level(logging.WARNING):
        get([path1, path2])

    assert not any("units" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "attr, value1, value2",
    [("scenario", "ssp245", "ssp585"), ("baseyear", 2005, 2000)],
)
def test_get_projections_raises_on_mismatched_global_attrs(
    tmp_path, attr, value1, value2
):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, attrs={attr: value1})
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, attrs={attr: value2})

    with pytest.raises(WorkflowTotalerError, match=f"different values of '{attr}'"):
        get([path1, path2])


def test_get_projections_warns_when_global_attrs_missing(tmp_path, caplog):
    attrs = {"scenario": "ssp245", "baseyear": 2005}
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, attrs=attrs)
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS)

    with caplog.at_level(logging.WARNING):
        result = get([path1, path2])

    assert result.sizes["file"] == 2
    messages = [r.getMessage() for r in caplog.records]
    for attr in ("scenario", "baseyear"):
        assert any(f"don't record '{attr}'" in m and "file2.nc" in m for m in messages)


def test_get_projections_totals_common_years_when_year_steps_differ(tmp_path, caplog):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS)
    path2 = write_component_dataset(tmp_path / "file2.nc", list(range(2020, 2161, 5)))

    with caplog.at_level(logging.WARNING):
        result = get([path1, path2])

    assert result["years"].values.tolist() == YEARS
    messages = [r.getMessage() for r in caplog.records]
    assert any("year step of 5" in m and "file2.nc" in m for m in messages)
    assert any("Years differ" in m for m in messages)


def test_get_projections_raises_when_no_years_in_range(tmp_path):
    path = write_component_dataset(tmp_path / "file1.nc", list(range(2200, 2301, 10)))

    with pytest.raises(WorkflowTotalerError, match="no years between"):
        get([path])


def test_get_projections_raises_when_dims_are_missing(tmp_path):
    path = tmp_path / "file1.nc"
    xr.Dataset(
        {"sea_level_change": (("samples", "years"), np.ones((3, len(YEARS))))},
        coords={"samples": np.arange(3), "years": YEARS},
    ).to_netcdf(path)

    with pytest.raises(WorkflowTotalerError, match="expected"):
        get([path])


def test_total_of_matching_files_from_disk_is_correct(tmp_path):
    kwargs = dict(locations=(1, 2), lat=[10.0, 20.0], lon=[5.0, 6.0])
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, value=1.0, **kwargs)
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, value=2.5, **kwargs)

    result = total_projections(format_projections(get([path1, path2])), "wf")

    assert result["sea_level_change"].dims == CANONICAL_COORD_ORDER
    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)
    np.testing.assert_array_equal(result["lat"].values, [10.0, 20.0])


def test_get_projections_records_absolute_paths(tmp_path, monkeypatch):
    # 0.2.1 recorded absolute paths, because open_mfdataset made them absolute.
    write_component_dataset(tmp_path / "file1.nc", YEARS)
    monkeypatch.chdir(tmp_path)

    result = get(["file1.nc"])

    assert result["file"].values.tolist() == [str(tmp_path / "file1.nc")]
