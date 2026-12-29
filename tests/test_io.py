import numpy as np
import xarray as xr

from facts_total.io import read_component, write_totaled_projections


def make_totaled_dataset():
    """Helper function to build a minimal totaled dataset directly, so these
    tests depend only on io.py."""
    years = np.arange(2020, 2161, 10)
    return xr.Dataset(
        {
            "sea_level_change": xr.DataArray(
                np.full((100, len(years), 1), 2.0),
                dims=("samples", "years", "locations"),
                attrs={
                    "units": "mm",
                    "missing_value": np.nan,
                    "workflow_name": "test_workflow",
                },
            ),
            "lat": xr.DataArray([0.0], dims="locations"),
            "lon": xr.DataArray([100.0], dims="locations"),
        },
        coords={"samples": np.arange(100), "years": years, "locations": [12]},
        attrs={
            "source": "FACTS2: Post-processing total among available "
            "contributors: file0.nc,file1.nc"
        },
    )


def test_write_totaled_projections_data_roundtrips(tmp_path):
    outpath = tmp_path / "totaled.nc"
    totaled_ds = make_totaled_dataset()

    write_totaled_projections(str(outpath), totaled_ds)

    with xr.open_dataset(outpath) as reread_ds:
        np.testing.assert_allclose(
            reread_ds["sea_level_change"].values,
            totaled_ds["sea_level_change"].values,
            rtol=1e-6,
        )


def test_write_totaled_projections_stores_sea_level_change_as_float32(tmp_path):
    outpath = tmp_path / "totaled.nc"
    totaled_ds = make_totaled_dataset()

    write_totaled_projections(str(outpath), totaled_ds)

    with xr.open_dataset(outpath) as reread_ds:
        assert reread_ds["sea_level_change"].dtype == np.float32


def test_write_totaled_projections_applies_compression_encoding(tmp_path):
    outpath = tmp_path / "totaled.nc"
    totaled_ds = make_totaled_dataset()

    write_totaled_projections(str(outpath), totaled_ds)

    with xr.open_dataset(outpath) as reread_ds:
        encoding = reread_ds["sea_level_change"].encoding
        assert encoding["zlib"] is True
        assert encoding["complevel"] == 4


def test_write_totaled_projections_preserves_attrs(tmp_path):
    outpath = tmp_path / "totaled.nc"
    totaled_ds = make_totaled_dataset()

    write_totaled_projections(str(outpath), totaled_ds)

    with xr.open_dataset(outpath) as reread_ds:
        assert reread_ds.attrs["source"] == totaled_ds.attrs["source"]
        assert (
            reread_ds["sea_level_change"].attrs["workflow_name"]
            == totaled_ds["sea_level_change"].attrs["workflow_name"]
        )
        assert (
            reread_ds["sea_level_change"].attrs["units"]
            == totaled_ds["sea_level_change"].attrs["units"]
        )


def test_read_component_reads_without_checking_or_reordering(tmp_path):
    # Checks live in facts_total.checks, so read_component accepts any layout.
    path = tmp_path / "file1.nc"
    xr.Dataset({"sea_level_change": (("years", "samples"), np.ones((2, 3)))}).to_netcdf(
        path
    )

    component = read_component(str(path))

    assert component.path == str(path)
    assert component.ds["sea_level_change"].dims == ("years", "samples")
