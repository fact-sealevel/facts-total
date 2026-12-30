"""Helpers shared by the test modules."""

import numpy as np
import xarray as xr

from facts_total.core import to_internal_layout, to_internal_names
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
    legacy_names=True,
):
    """A minimal component-level projections dataset in the legacy layout, or
    with legacy_names=False the new RSL layout (singular names). dim_order
    always uses the legacy names. lat and lon are added only when given."""
    sizes = {"samples": n_samples, "years": len(years), "locations": len(locations)}
    shape = [sizes[d] for d in dim_order]
    slc = xr.DataArray(
        np.array(np.broadcast_to(value, shape), dtype=float), dims=dim_order
    )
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
    return ds if legacy_names else to_internal_names(ds)


def make_component(path="file.nc", **kwargs):
    """A ComponentFile held in memory, as load_and_check gives it: renamed and
    converted to an internal layout. For tests that don't need a file."""
    ds = to_internal_names(make_component_dataset(**kwargs))
    return to_internal_layout(ComponentFile(path=path, ds=ds))


def write_component_dataset(path, years=YEARS, **kwargs):
    """Writes a minimal component-level projections dataset to a netCDF file."""
    make_component_dataset(years=years, **kwargs).to_netcdf(path)
    return path


def make_new_gmsl_dataset(
    years=YEARS,
    regions=None,
    budget_term="glaciers",
    n_samples=100,
    dim_order=("sample", "year", "budget_term", "source_region"),
    units="mm",
    attrs=None,
):
    """A new-layout GMSL dataset: one budget_term, one or more source_regions,
    and no location, lat or lon. regions maps each source_region to a scalar
    or a (sample, year) array; default {"global": 1.0}."""
    regions = regions or {"global": 1.0}
    data = np.stack(
        [np.broadcast_to(v, (n_samples, len(years))) for v in regions.values()],
        axis=-1,
    ).astype(float)[:, :, None, :]
    slc = xr.DataArray(
        data, dims=("sample", "year", "budget_term", "source_region")
    ).transpose(*dim_order)
    if units is not None:
        slc.attrs["units"] = units
    return xr.Dataset(
        {"sea_level_change": slc},
        coords={
            "sample": np.arange(n_samples),
            "year": np.array(years),
            "budget_term": [budget_term],
            "source_region": list(regions),
        },
        attrs=attrs or {},
    )


def write_new_gmsl_dataset(path, years=YEARS, **kwargs):
    """Writes make_new_gmsl_dataset(years, **kwargs) to a netCDF file."""
    make_new_gmsl_dataset(years=years, **kwargs).to_netcdf(path)
    return path


LAYOUTS = ["new_gmsl", "legacy_gmsl", "new_rsl", "legacy_rsl"]


def write_layout(path, layout, value, reverse_dims=False):
    """Writes a file of one of LAYOUTS, with every value equal to value."""
    if layout == "new_gmsl":
        dims = ("sample", "year", "budget_term", "source_region")
        return write_new_gmsl_dataset(
            path,
            regions={"global": value},
            dim_order=dims[::-1] if reverse_dims else dims,
        )
    dims = ("samples", "years", "locations")
    kwargs = {"dim_order": dims[::-1] if reverse_dims else dims, "value": value}
    if layout.endswith("gmsl"):
        kwargs.update(locations=(-1,), lat=[np.inf], lon=[np.inf])
    else:
        kwargs.update(locations=(1, 2), lat=[10.0, 20.0], lon=[5.0, 6.0])
    return write_component_dataset(
        path, legacy_names=layout.startswith("legacy"), **kwargs
    )
