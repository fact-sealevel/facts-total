import os
from dataclasses import dataclass
from typing import List, Optional
import xarray as xr
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class WorkflowTotalerError(Exception):
    pass


CANONICAL_COORD_ORDER = ("samples", "years", "locations")

# Global attributes that must agree between files when they're present.
MATCHING_GLOBAL_ATTRS = ("scenario", "baseyear")

# Units that sea_level_change may declare.
ACCEPTED_UNITS = "mm"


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


@dataclass
class ComponentFile:
    """One input file after it has been read and subsetted to the pyear range."""

    path: str
    ds: xr.Dataset
    # Step between years, or None if the file has a single year.
    year_step: Optional[int]


def read_component(
    path: str, pyear_start: int, pyear_end: int, pyear_step: int
) -> ComponentFile:
    """
    Reads one component-level projection file, subsets it to the pyear range,
    checks its year step and puts 'sea_level_change' in canonical dimension order.

    Raises
    ------
    WorkflowTotalerError
        If the file has no years in the pyear range, its year steps aren't
        uniform, or 'sea_level_change' doesn't have the canonical dimensions.
    """
    ds = xr.open_dataset(path, chunks="auto")

    if ds["years"].min().item() != pyear_start or ds["years"].max().item() != pyear_end:
        logger.warning(
            "\n ⚠️ ⚠️ Warning ⚠️ ⚠️: \nThe dataset being processed (%s) has a years "
            "dimension from %s to %s, which does not match the provided pyear-start "
            "(%s) and pyear-end (%s). Subsetting dataset to provided pyear values.",
            path,
            ds["years"].min().item(),
            ds["years"].max().item(),
            pyear_start,
            pyear_end,
        )
        ds = ds.sel(years=slice(pyear_start, pyear_end))

    if ds.sizes["years"] == 0:
        raise WorkflowTotalerError(
            f"{path} has no years between pyear-start ({pyear_start}) and "
            f"pyear-end ({pyear_end})."
        )

    year_step = None
    if ds.sizes["years"] > 1:
        steps = np.unique(np.diff(ds["years"].values))
        if len(steps) != 1:
            raise WorkflowTotalerError(
                f"Year steps in {path} are not uniform. The step values are: {steps}"
            )
        year_step = steps[0].item()
        if year_step != pyear_step:
            logger.warning(
                "\n ⚠️ ⚠️ Warning ⚠️ ⚠️: \nThe dataset being processed (%s) has a years "
                "dimension with step %s, which does not match the provided "
                "pyear-step (%s). Check that you did not make a mistake specifying "
                "the totaling command or the individual modules.",
                path,
                year_step,
                pyear_step,
            )

    ds = normalize_slc_dim_order(ds)
    core = tuple(d for d in ds["sea_level_change"].dims if d in CANONICAL_COORD_ORDER)
    if core != CANONICAL_COORD_ORDER:
        raise WorkflowTotalerError(
            f"sea_level_change in {path} has dimensions "
            f"{ds['sea_level_change'].dims}; expected {CANONICAL_COORD_ORDER}."
        )

    return ComponentFile(path=path, ds=ds, year_step=year_step)


def _is_global(component: ComponentFile) -> bool:
    return np.array_equal(component.ds["locations"].values, [-1])


def _describe_values(values: np.ndarray) -> str:
    if len(values) == 0:
        return "no values"
    return f"{len(values)} values, {values[0]} to {values[-1]}"


def check_components_match(components: List[ComponentFile]) -> None:
    """
    Checks that component files can be totaled together: they share the same
    year step, samples, years and locations, are all global or all local, agree
    on lat and lon (local files), declare sea_level_change in mm, and record the
    same scenario and baseyear.

    Raises
    ------
    WorkflowTotalerError
        Naming the files and what differs, at the first check that fails.
    """
    for component in components:
        units = component.ds["sea_level_change"].attrs.get("units")
        if units is not None and units != ACCEPTED_UNITS:
            raise WorkflowTotalerError(
                f"sea_level_change in {component.path} has units '{units}'; "
                f"expected '{ACCEPTED_UNITS}'."
            )

    global_paths = [c.path for c in components if _is_global(c)]
    local_paths = [c.path for c in components if not _is_global(c)]
    if global_paths and local_paths:
        raise WorkflowTotalerError(
            "Global (locations = -1) and local files can't be totaled together. "
            f"Global: {global_paths}. Local: {local_paths}."
        )

    steps = {c.path: c.year_step for c in components if c.year_step is not None}
    if len(set(steps.values())) > 1:
        raise WorkflowTotalerError(
            "Year steps are not the same across all datasets. Check default values "
            f"of --pyear-step in these modules. Received: {steps}"
        )

    first = components[0]
    for other in components[1:]:
        for dim in CANONICAL_COORD_ORDER:
            first_values = first.ds[dim].values
            other_values = other.ds[dim].values
            if not np.array_equal(first_values, other_values):
                raise WorkflowTotalerError(
                    f"'{dim}' differs between {first.path} "
                    f"({_describe_values(first_values)}) and {other.path} "
                    f"({_describe_values(other_values)}). Files must have the same "
                    f"'{dim}' to be totaled."
                )

        if not local_paths:
            continue
        for coord in ("lat", "lon"):
            if coord not in first.ds or coord not in other.ds:
                continue
            if not np.array_equal(
                first.ds[coord].values, other.ds[coord].values, equal_nan=True
            ):
                raise WorkflowTotalerError(
                    f"'{coord}' differs between {first.path} and {other.path} for "
                    "the same locations."
                )

    for attr in MATCHING_GLOBAL_ATTRS:
        recorded = {c.path: c.ds.attrs[attr] for c in components if attr in c.ds.attrs}
        missing = [c.path for c in components if attr not in c.ds.attrs]
        if len({str(v) for v in recorded.values()}) > 1:
            raise WorkflowTotalerError(
                f"Files record different values of '{attr}': {recorded}"
            )
        if missing:
            logger.warning(
                "\n ⚠️ ⚠️ Warning ⚠️ ⚠️: \nThese files don't record '%s', so it "
                "can't be checked against the other files: %s",
                attr,
                missing,
            )


def get_projections(
    paths_list: List[str], pyear_start: int, pyear_end: int, pyear_step: int
) -> xr.Dataset:
    """
    Reads in component-level projection datasets from NetCDF files, checks that
    they can be totaled together, and combines them along a new 'file'
    dimension whose values are the input paths.

    Returns
    -------
    xr.Dataset
        Combined projections dataset with a new 'file' dimension.

    Raises
    ------
    WorkflowTotalerError
        If a file can't be read as a component, or the files don't match.
    """
    # Create a list of ComponentFile objects by reading each path and
    # subsetting to the provided pyear range. Paths are made absolute, as
    # open_mfdataset did in 0.2.1, so the 'file' coordinate and the 'source'
    # attribute record the same paths however the files were passed.
    components = [
        read_component(os.path.abspath(str(path)), pyear_start, pyear_end, pyear_step)
        for path in paths_list
    ]
    # check that component files can be validly totaled (ie. same baseyear, scenario, lat/lon if applicable, and not mixing global and local files)
    check_components_match(components)

    # join="exact" so that files which don't line up raise instead of being
    # NaN-filled. The checks above should already have caught any mismatch.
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
        Combined projections dataset, as returned by `get_projections`. It must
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
