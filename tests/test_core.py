import logging

import numpy as np
import pytest
import xarray as xr

from facts_total.core import (
    CANONICAL_COORD_ORDER,
    WorkflowTotalerError,
    format_projections,
    get_projections,
    normalize_slc_dim_order,
    total_projections,
)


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
    n_locations = sizes["locations"]
    lat_values = (
        np.arange(n_files * n_locations).reshape(n_files, n_locations).astype(float)
    )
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


def write_component_dataset(
    path,
    years,
    dim_order=("years", "samples", "locations"),
    n_samples=100,
    locations=(12,),
    lat=None,
    lon=None,
    units=None,
    attrs=None,
    value=1.0,
):
    """Helper function to write a minimal component-level projections dataset
    to a netcdf file, suitable as input to get_projections. lat and lon are
    written only when given."""

    sizes = {"samples": n_samples, "years": len(years), "locations": len(locations)}
    shape = [sizes[d] for d in dim_order]
    slc = xr.DataArray(np.full(shape, value), dims=dim_order)
    if units is not None:
        slc.attrs["units"] = units
    ds = xr.Dataset(
        {"sea_level_change": slc},
        coords={
            "samples": np.arange(sizes["samples"]),
            "years": np.array(years),
            "locations": np.array(locations),
        },
        attrs=attrs or {},
    )
    if lat is not None:
        ds["lat"] = ("locations", np.array(lat, dtype=float))
    if lon is not None:
        ds["lon"] = ("locations", np.array(lon, dtype=float))
    ds.to_netcdf(path)
    return path


def test_normalize_dim_order_nonstandard():
    ds = make_dataset(("years", "samples", "locations"))
    result = normalize_slc_dim_order(ds)
    assert result["sea_level_change"].dims == ("samples", "years", "locations")


def test_normalize_dim_order_already_canonical():
    ds = make_dataset(("samples", "years", "locations"))
    result = normalize_slc_dim_order(ds)
    assert result["sea_level_change"].dims == ("samples", "years", "locations")


def test_normalize_dim_data_unchanged():
    ds = make_dataset(("years", "locations", "samples"))
    result = normalize_slc_dim_order(ds)
    np.testing.assert_array_equal(
        result["sea_level_change"].values,
        ds["sea_level_change"].transpose("samples", "years", "locations").values,
    )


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
    np.testing.assert_array_equal(
        result["sea_level_change"].values,
        formatted["sea_level_change"].sum(dim="file").values,
    )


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


def test_get_projections_combines_multiple_files_along_file_dim(tmp_path):
    years = list(range(2020, 2161, 10))
    path1 = write_component_dataset(tmp_path / "file1.nc", years)
    path2 = write_component_dataset(tmp_path / "file2.nc", years)

    result = get_projections(
        paths_list=[str(path1), str(path2)],
        pyear_start=2020,
        pyear_end=2160,
        pyear_step=10,
    )

    assert result.sizes["file"] == 2
    assert sorted(result["file"].values.tolist()) == sorted([str(path1), str(path2)])


def test_get_projections_subsets_years_when_range_mismatches_pyear_bounds(
    tmp_path, caplog
):
    years = list(range(2010, 2171, 10))
    path = write_component_dataset(tmp_path / "file1.nc", years)

    with caplog.at_level(logging.WARNING):
        result = get_projections(
            paths_list=[str(path)],
            pyear_start=2020,
            pyear_end=2160,
            pyear_step=10,
        )

    assert result["years"].min().item() == 2020
    assert result["years"].max().item() == 2160
    assert any("does not match" in record.message for record in caplog.records)


def test_get_projections_raises_on_nonuniform_step_within_file(tmp_path):
    years = [2020, 2030, 2050]
    path = write_component_dataset(tmp_path / "file1.nc", years)

    with pytest.raises(WorkflowTotalerError, match="not uniform"):
        get_projections(
            paths_list=[str(path)],
            pyear_start=2020,
            pyear_end=2050,
            pyear_step=10,
        )


def test_get_projections_normalizes_dim_order_per_file(tmp_path):
    years = list(range(2020, 2161, 10))
    path = write_component_dataset(
        tmp_path / "file1.nc", years, dim_order=("locations", "years", "samples")
    )

    result = get_projections(
        paths_list=[str(path)],
        pyear_start=2020,
        pyear_end=2160,
        pyear_step=10,
    )

    dims = tuple(
        d for d in result["sea_level_change"].dims if d in CANONICAL_COORD_ORDER
    )
    assert dims == CANONICAL_COORD_ORDER


# --- Checks that files belong together ------------------------------------

YEARS = list(range(2020, 2161, 10))


def get(paths, pyear_start=2020, pyear_end=2160, pyear_step=10):
    return get_projections(
        paths_list=[str(p) for p in paths],
        pyear_start=pyear_start,
        pyear_end=pyear_end,
        pyear_step=pyear_step,
    )


def test_get_projections_raises_on_mismatched_samples(tmp_path):
    # Previously gave [2, 2, 2, 1, 1] along samples without an error.
    path1 = write_component_dataset(tmp_path / "five.nc", YEARS, n_samples=5)
    path2 = write_component_dataset(tmp_path / "three.nc", YEARS, n_samples=3)

    with pytest.raises(WorkflowTotalerError, match="'samples' differs") as err:
        get([path1, path2])
    assert "five.nc" in str(err.value) and "three.nc" in str(err.value)


def test_get_projections_raises_on_mismatched_years_after_subsetting(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS)
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS[:-1])

    with pytest.raises(WorkflowTotalerError, match="'years' differs"):
        get([path1, path2])


def test_get_projections_accepts_years_that_match_after_subsetting(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS)
    path2 = write_component_dataset(tmp_path / "file2.nc", list(range(2010, 2171, 10)))

    result = get([path1, path2])
    assert result["years"].values.tolist() == YEARS


def test_get_projections_raises_on_mismatched_locations(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, locations=(1, 2))
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, locations=(1, 3))

    with pytest.raises(WorkflowTotalerError, match="'locations' differs"):
        get([path1, path2])


def test_get_projections_raises_on_global_and_local_mixed(tmp_path):
    path1 = write_component_dataset(tmp_path / "global.nc", YEARS, locations=(-1,))
    path2 = write_component_dataset(tmp_path / "local.nc", YEARS, locations=(12,))

    with pytest.raises(WorkflowTotalerError, match="Global .* and local") as err:
        get([path1, path2])
    assert "global.nc" in str(err.value) and "local.nc" in str(err.value)


def test_get_projections_raises_on_mismatched_lat_for_local_files(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, lat=[10.0], lon=[5.0])
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, lat=[11.0], lon=[5.0])

    with pytest.raises(WorkflowTotalerError, match="'lat' differs"):
        get([path1, path2])


def test_get_projections_raises_on_mismatched_lon_for_local_files(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, lat=[10.0], lon=[5.0])
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, lat=[10.0], lon=[6.0])

    with pytest.raises(WorkflowTotalerError, match="'lon' differs"):
        get([path1, path2])


def test_get_projections_ignores_lat_lon_for_global_files(tmp_path):
    kwargs = dict(locations=(-1,), lon=[0.0])
    path1 = write_component_dataset(
        tmp_path / "file1.nc", YEARS, lat=[np.inf], **kwargs
    )
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, lat=[0.0], **kwargs)

    result = get([path1, path2])
    assert result.sizes["file"] == 2


def test_get_projections_raises_on_units_other_than_mm(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, units="mm")
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, units="m")

    with pytest.raises(WorkflowTotalerError, match="units 'm'"):
        get([path1, path2])


def test_get_projections_accepts_mm_or_missing_units(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, units="mm")
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS)

    result = get([path1, path2])
    assert result.sizes["file"] == 2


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


def test_get_projections_raises_when_year_steps_differ_between_files(tmp_path):
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS)
    path2 = write_component_dataset(tmp_path / "file2.nc", list(range(2020, 2161, 5)))

    with pytest.raises(WorkflowTotalerError, match="Year steps are not the same"):
        get([path1, path2])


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


def test_total_of_matching_files_is_correct(tmp_path):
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
