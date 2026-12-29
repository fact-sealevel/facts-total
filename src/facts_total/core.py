import os
from dataclasses import dataclass
from typing import List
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

# Location written for global files. Inputs may use -1 or inf.
GLOBAL_LOCATION = -1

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
    """One input file, as read."""

    path: str
    ds: xr.Dataset


def read_component(path: str) -> ComponentFile:
    """
    Reads one component-level projection file and puts 'sea_level_change' in
    canonical dimension order. Doesn't check or subset it: see `check_inputs`
    and `select_common_coords`.
    """
    ds = normalize_slc_dim_order(xr.open_dataset(path, chunks="auto"))
    return ComponentFile(path=path, ds=ds)


def _is_global(component: ComponentFile) -> bool:
    """A file is global if its only location is the placeholder -1 or inf."""
    locations = component.ds["locations"].values
    return len(locations) == 1 and (locations[0] == -1 or locations[0] == np.inf)


def _with_global_location(component: ComponentFile) -> ComponentFile:
    """Gives a global file the location -1, whichever placeholder it uses, so
    that global files using -1 and inf line up."""
    if not _is_global(component):
        return component
    ds = component.ds.assign_coords(locations=[GLOBAL_LOCATION])
    return ComponentFile(path=component.path, ds=ds)


def _describe_values(values: np.ndarray) -> str:
    if len(values) == 0:
        return "no values"
    return f"{len(values)} values, {values[0]} to {values[-1]}"


def _years_in_range(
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


def _common_values(arrays: List[np.ndarray]) -> np.ndarray:
    """Values found in every array, in the order of the first."""
    first = arrays[0]
    keep = np.ones(len(first), dtype=bool)
    for other in arrays[1:]:
        keep &= np.isin(first, other)
    return first[keep]


def _warn(message: str, *args) -> None:
    logger.warning("\n ⚠️ ⚠️ Warning ⚠️ ⚠️: \n" + message, *args)


def check_inputs(
    components: List[ComponentFile],
    pyear_start: int,
    pyear_end: int,
    pyear_step: int,
) -> None:
    """
    Checks that component files can be totaled together. This is the only
    place that decides what facts-total refuses and what it only warns about.

    It raises only where a total would be invalid or impossible, and warns
    where compatibility is the user's responsibility, such as time ranges and
    year steps. It doesn't change the files: `select_common_coords` then
    selects what is totaled.

    Parameters
    ----------
    components : list of ComponentFile
        Files as returned by `read_component`.
    pyear_start : int
        First year to total. Files are subset to it.
    pyear_end : int
        Last year to total. Files are subset to it.
    pyear_step : int
        Expected step between years. Only used for warnings.

    Raises
    ------
    WorkflowTotalerError
        Naming the files involved, if:

        - 'sea_level_change' lacks the 'samples', 'years' or 'locations'
          dimension;
        - a file has no years between pyear_start and pyear_end, or the files
          have no years or locations in common;
        - global (locations = -1 or inf) and local files are mixed;
        - 'samples' differ between files;
        - files record different 'scenario' or 'baseyear' global attributes.

    Warns
    -----
    Logs a warning, and carries on, if:

    - a file's years extend beyond the pyear range (it is subset to the specified range);
    - a file's year steps aren't uniform, or differ from pyear_step;
    - years or locations differ between files (only the common ones are
      totaled);
    - local files have different 'lat' or 'lon' (the first file's are used);
    - 'sea_level_change' declares units other than 'mm';
    - a file doesn't record 'scenario' or 'baseyear'.
    """
    # --- Each file ---
    for component in components:
        path, ds = component.path, component.ds

        # extract the core dimensions of sea_level_change data array, ignoring any extra dims
        core = tuple(
            d for d in ds["sea_level_change"].dims if d in CANONICAL_COORD_ORDER
        )
        # raise an error if the core dimensions of sea_level_change don't match the expected canonical order
        # normalize_slc_dim_order should have already reordered the dimensions, so this is a sanity check
        if core != CANONICAL_COORD_ORDER:
            raise WorkflowTotalerError(
                f"sea_level_change in {path} has dimensions "
                f"{ds['sea_level_change'].dims}; expected {CANONICAL_COORD_ORDER}."
            )
        # extract values of year coord from dataset and check if they are within the specified pyear range
        years = ds["years"].values
        if years.min() != pyear_start or years.max() != pyear_end:
            _warn(
                "%s has years from %s to %s, which does not match the provided "
                "pyear-start (%s) and pyear-end (%s). Subsetting it to the "
                "provided pyear values.",
                path,
                years.min(),
                years.max(),
                pyear_start,
                pyear_end,
            )

        in_range = _years_in_range(component, pyear_start, pyear_end)
        if len(in_range) == 0:
            raise WorkflowTotalerError(
                f"{path} has no years between pyear-start ({pyear_start}) and "
                f"pyear-end ({pyear_end})."
            )

        steps = np.unique(np.diff(in_range))
        if len(steps) > 1:
            _warn("Year steps in %s are not uniform: %s", path, steps)
        elif len(steps) == 1 and steps[0] != pyear_step:
            _warn(
                "%s has a year step of %s, which does not match the provided "
                "pyear-step (%s). Check that you did not make a mistake "
                "specifying the totaling command or the individual modules.",
                path,
                steps[0],
                pyear_step,
            )

        units = ds["sea_level_change"].attrs.get("units")
        if units is not None and units != ACCEPTED_UNITS:
            _warn(
                "sea_level_change in %s has units '%s', not '%s'. Its values are "
                "added as they are, and the total is labelled '%s'.",
                path,
                units,
                ACCEPTED_UNITS,
                ACCEPTED_UNITS,
            )

    # --- Between files ---
    global_paths = [c.path for c in components if _is_global(c)]
    local_paths = [c.path for c in components if not _is_global(c)]
    if global_paths and local_paths:
        raise WorkflowTotalerError(
            "Global (locations = -1 or inf) and local files can't be totaled "
            "together. "
            f"Global: {global_paths}. Local: {local_paths}."
        )

    first = components[0]
    for other in components[1:]:
        if not np.array_equal(first.ds["samples"].values, other.ds["samples"].values):
            raise WorkflowTotalerError(
                f"'samples' differs between {first.path} "
                f"({_describe_values(first.ds['samples'].values)}) and "
                f"{other.path} ({_describe_values(other.ds['samples'].values)}). "
                "Files must have the same samples to be totaled."
            )

    years = {c.path: _years_in_range(c, pyear_start, pyear_end) for c in components}
    common_years = _common_values(list(years.values()))
    if len(common_years) == 0:
        raise WorkflowTotalerError(
            "The files have no years in common between pyear-start "
            f"({pyear_start}) and pyear-end ({pyear_end}): "
            + "; ".join(f"{p}: {_describe_values(y)}" for p, y in years.items())
        )
    if any(len(y) != len(common_years) for y in years.values()):
        _warn(
            "Years differ between files, so only the %s years they have in "
            "common (%s to %s) are totaled. Years in each file: %s",
            len(common_years),
            common_years[0],
            common_years[-1],
            "; ".join(f"{p}: {_describe_values(y)}" for p, y in years.items()),
        )

    locations = {
        c.path: _with_global_location(c).ds["locations"].values for c in components
    }
    common_locations = _common_values(list(locations.values()))
    if len(common_locations) == 0:
        raise WorkflowTotalerError(
            "The files have no locations in common: "
            + "; ".join(f"{p}: {_describe_values(v)}" for p, v in locations.items())
        )
    if any(len(v) != len(common_locations) for v in locations.values()):
        _warn(
            "Locations differ between files, so only the %s locations they have "
            "in common are totaled. Locations in each file: %s",
            len(common_locations),
            "; ".join(f"{p}: {_describe_values(v)}" for p, v in locations.items()),
        )

    if local_paths:
        for other in components[1:]:
            for coord in ("lat", "lon"):
                if coord not in first.ds or coord not in other.ds:
                    continue
                first_values = first.ds[coord].sel(locations=common_locations)
                other_values = other.ds[coord].sel(locations=common_locations)
                if not np.array_equal(
                    first_values.values, other_values.values, equal_nan=True
                ):
                    _warn(
                        "'%s' differs between %s and %s for the same locations. "
                        "The total uses the values from %s.",
                        coord,
                        first.path,
                        other.path,
                        first.path,
                    )

    for attr in MATCHING_GLOBAL_ATTRS:
        recorded = {c.path: c.ds.attrs[attr] for c in components if attr in c.ds.attrs}
        missing = [c.path for c in components if attr not in c.ds.attrs]
        if len({str(v) for v in recorded.values()}) > 1:
            raise WorkflowTotalerError(
                f"Files record different values of '{attr}': {recorded}"
            )
        if missing:
            _warn(
                "These files don't record '%s', so it can't be checked against "
                "the other files: %s",
                attr,
                missing,
            )


def select_common_coords(
    components: List[ComponentFile], pyear_start: int, pyear_end: int
) -> List[ComponentFile]:
    """
    Subsets each file to the pyear range, and to the years and locations that
    every file has, so that the files line up exactly. Call `check_inputs`
    first: it warns about anything this drops.
    """
    years = _common_values(
        [_years_in_range(c, pyear_start, pyear_end) for c in components]
    )
    components = [_with_global_location(c) for c in components]
    locations = _common_values([c.ds["locations"].values for c in components])
    return [
        ComponentFile(path=c.path, ds=c.ds.sel(years=years, locations=locations))
        for c in components
    ]


def get_projections(
    paths_list: List[str], pyear_start: int, pyear_end: int, pyear_step: int
) -> xr.Dataset:
    """
    Reads in component-level projection datasets from NetCDF files, checks that
    they can be totaled together, selects the years and locations they share,
    and combines them along a new 'file' dimension whose values are the input
    paths.

    Returns
    -------
    xr.Dataset
        Combined projections dataset with a new 'file' dimension.

    Raises
    ------
    WorkflowTotalerError
        If the files can't be totaled together (see `check_inputs`).
    """
    # Paths are made absolute, as open_mfdataset did in 0.2.1, so the 'file'
    # coordinate and the 'source' attribute record the same paths however the
    # files were passed.
    components = [read_component(os.path.abspath(str(path))) for path in paths_list]
    check_inputs(components, pyear_start, pyear_end, pyear_step)
    components = select_common_coords(components, pyear_start, pyear_end)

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
