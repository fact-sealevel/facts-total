"""Helpers shared by the test modules."""

import numpy as np
import xarray as xr

from facts_total.core import to_internal_names
from facts_total.io import ComponentFile

YEARS = list(range(2020, 2161, 10))


def make_component_dataset(
    years=YEARS,
    dim_order=("years", "samples", "locations"),
    n_samples=100,
    locations=(12,),
    lat=None,
    lon=None,
    units=None,
    attrs=None,
    value=1.0,
):
    """A minimal component-level projections dataset, using the legacy
    dimension names as files on disk do. lat and lon are added only when
    given."""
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
    return ds


def make_component(path="file.nc", **kwargs):
    """A ComponentFile held in memory, as load_and_check gives it: with the
    internal dimension names. For tests that don't need a file."""
    ds = to_internal_names(make_component_dataset(**kwargs))
    return ComponentFile(path=path, ds=ds)


def write_component_dataset(path, years=YEARS, **kwargs):
    """Writes a minimal component-level projections dataset to a netCDF file."""
    make_component_dataset(years=years, **kwargs).to_netcdf(path)
    return path
