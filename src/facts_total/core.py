from typing import List
import xarray as xr
import numpy as np
import pandas as pd
import logging

from facts_total.io import ComponentFile

logger = logging.getLogger(__name__)


class WorkflowTotalerError(Exception):
    pass


CANONICAL_COORD_ORDER = ("samples", "years", "locations")

# Location written for global files. Inputs may use -1 or inf.
GLOBAL_LOCATION = -1


def normalize_slc_dim_order(ds: xr.Dataset) -> xr.Dataset:
    """
    Transposes the 'sea_level_change' variable of a dataset to match
    CANONICAL_COORD_ORDER, if its dimensions match that order's dimensions.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset containing a 'sea_level_change' variable.

    Returns
    -------
    xr.Dataset
        Dataset with 'sea_level_change' transposed to the canonical dimension
        order, or unchanged if its dimensions don't match.
    """

    ds["sea_level_change"] = ds["sea_level_change"].transpose(
        ..., *CANONICAL_COORD_ORDER, missing_dims="ignore"
    )
    return ds


def is_global(component: ComponentFile) -> bool:
    """A file is global if its only location is the placeholder -1 or inf."""
    locations = component.ds["locations"].values
    return len(locations) == 1 and (locations[0] == -1 or locations[0] == np.inf)


def with_global_location(component: ComponentFile) -> ComponentFile:
    """Gives a global file the location -1, whichever placeholder it uses, so
    that global files using -1 and inf line up."""
    if not is_global(component):
        return component
    ds = component.ds.assign_coords(locations=[GLOBAL_LOCATION])
    return ComponentFile(path=component.path, ds=ds)


def years_in_range(
    component: ComponentFile, pyear_start: int, pyear_end: int
) -> np.ndarray:
    """
    Extracts the years from a ComponentFile's dataset that fall within the specified range.

    Parameters
    ----------
    component : ComponentFile
        A ComponentFile object containing the dataset with a 'years' coordinate.
    pyear_start : int
        First year in the specified range.
    pyear_end : int
        Last year in the specified range.

    Returns
    -------
    np.ndarray
        Array of years within the specified range.
    """
    years = component.ds["years"].values
    return years[(years >= pyear_start) & (years <= pyear_end)]


def common_values(arrays: List[np.ndarray]) -> np.ndarray:
    """Values found in every array, in the order of the first."""
    first = arrays[0]
    keep = np.ones(len(first), dtype=bool)
    for other in arrays[1:]:
        keep &= np.isin(first, other)
    return first[keep]


def select_common_coords(
    components: List[ComponentFile], pyear_start: int, pyear_end: int
) -> List[ComponentFile]:
    """
    Subsets each file to the pyear range, and to the years and locations that
    every file has, so that the files line up exactly, and puts
    'sea_level_change' in canonical dimension order. Call
    `facts_total.checks.check_inputs` first: it reports anything this drops.
    """
    years = common_values(
        [years_in_range(c, pyear_start, pyear_end) for c in components]
    )
    components = [with_global_location(c) for c in components]
    locations = common_values([c.ds["locations"].values for c in components])
    return [
        ComponentFile(
            path=c.path,
            ds=normalize_slc_dim_order(c.ds.sel(years=years, locations=locations)),
        )
        for c in components
    ]


def combine_components(components: List[ComponentFile]) -> xr.Dataset:
    """
    Combines component files along a new 'file' dimension whose values are
    their paths.

    Doesn't check the files: call `facts_total.checks.check_inputs` and
    `select_common_coords` first.

    Returns
    -------
    xr.Dataset
        Combined projections dataset with a new 'file' dimension.
    """
    # join="exact" so that files which don't line up raise instead of being
    # NaN-filled. select_common_coords should already have lined them up.
    # may want to change coords from 'different' to 'minimal' in future. this
    # would be stricter and more correct but could cause issues in future if
    # there are unexpected coords, ie. maybe lat/lon stored differently
    return xr.concat(
        [c.ds for c in components],
        dim=pd.Index([c.path for c in components], name="file"),
        data_vars="all",
        coords="different",
        compat="equals",
        join="exact",
        combine_attrs="override",
    )


def format_projections(combined_ds: xr.Dataset) -> xr.Dataset:
    """
    Prepares the combined projections dataset for totaling.

    Casts 'lat' and 'lon' to float32 and keeps them along 'locations' only,
    taking their values from the first file. Records the input paths in the
    'source' attribute, and puts 'sea_level_change' in canonical dimension order.

    Parameters
    ----------
    combined_ds : xr.Dataset
        Combined projections dataset, as returned by `combine_components`. It must
        have a 'file' dimension, a 'sea_level_change' variable with the
        dimensions in CANONICAL_COORD_ORDER, and 'lat' and 'lon' variables along
        'file' and 'locations'.

    Returns
    -------
    xr.Dataset
        Dataset with 'lat' and 'lon' along 'locations' only, a 'source'
        attribute listing the input files, and 'sea_level_change' in
        canonical dimension order. 'sea_level_change' still has the 'file'
        dimension.

    Raises
    ------
    WorkflowTotalerError
        If 'sea_level_change' doesn't have the dimensions in
        CANONICAL_COORD_ORDER after reordering.
    """
    # format la/lon variables (want them to exist along locations dim only, not files)
    if "locations" not in combined_ds.coords:
        combined_ds = combined_ds.set_coords("locations")
    combined_ds = combined_ds.set_coords(["lat", "lon"])
    coord_ls = ["lat", "lon"]
    for coord in coord_ls:
        combined_ds[coord] = combined_ds[coord].astype("float32")
        combined_ds[coord].load()

    # detach lat lon from file dim
    lat_keep = combined_ds.lat.isel(file=0)
    lon_keep = combined_ds.lon.isel(file=0)
    combined_ds = combined_ds.assign_coords(
        lat=("locations", lat_keep.values), lon=("locations", lon_keep.values)
    )
    combined_ds = combined_ds.reset_coords(["lat", "lon"])

    # Format filename data to track cubes included in total
    # this is a hacky (temp) replacement for how its handled in facts1 using
    # os.listdir() for nc files in the experiment output dir
    source_cubes = combined_ds["file"].values.tolist()

    # Add sources files to attrs for tracking
    combined_ds.attrs.update(
        {
            "source": "FACTS2: Post-processing total among available contributors: {}".format(
                ",".join(source_cubes)
            )
        }
    )
    # Normalize dimension order
    combined_ds = normalize_slc_dim_order(combined_ds)

    # check that order is correct
    dim_order = tuple(
        d for d in combined_ds["sea_level_change"].dims if d in CANONICAL_COORD_ORDER
    )
    if dim_order != CANONICAL_COORD_ORDER:
        raise WorkflowTotalerError(
            f"Received ds with dims in following order: {dim_order}, expected "
            f"{CANONICAL_COORD_ORDER}"
        )
    return combined_ds


def total_projections(ds: xr.Dataset, workflow_name: str) -> xr.Dataset:
    # make copy of attrs
    attrs = ds.attrs.copy()

    ds = ds.sum(dim="file")

    # Define missing value for netCDFs
    nc_missing_value = np.nan
    ds["sea_level_change"].attrs = {
        "units": "mm",
        "missing_value": nc_missing_value,
        "workflow_name": workflow_name,
    }
    ds.attrs = attrs
    return ds
