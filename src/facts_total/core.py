from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from typing import Dict, List, Optional
import xarray as xr
import numpy as np
import pandas as pd
import logging

from facts_total.io import ComponentFile

logger = logging.getLogger(__name__)


class WorkflowTotalerError(Exception):
    pass


# Internal layouts of 'sea_level_change'. Input files may use the legacy
# plural names and other layouts; load_and_check converts them on reading
# (to_internal_names, to_internal_layout), and to_legacy_layout converts the
# total back just before writing.
GMSL_DIMS = ("sample", "year")
RSL_DIMS = ("sample", "year", "location")

# Dimensions a new-layout GMSL file has as well as GMSL_DIMS. They are summed
# over on reading.
NEW_GMSL_EXTRA_DIMS = ("budget_term", "source_region")

ACCEPTED_LAYOUTS = (
    "new GMSL (sample, year, budget_term, source_region); "
    "new RSL (sample, year, location); "
    "legacy GMSL or RSL (samples, years, locations)"
)

# Legacy dimension name -> internal dimension name.
LEGACY_TO_INTERNAL_NAMES = {
    "samples": "sample",
    "years": "year",
    "locations": "location",
}

# Placeholders a legacy GMSL file uses, and the GMSL total is written with:
# a single location of -1 (inputs may also use inf), and lat and lon of inf.
GLOBAL_LOCATION = -1
GMSL_PLACEHOLDER_LAT_LON = np.inf

# Global attributes that inputs record and the total carries over. The
# 'attrs-match' check makes sure the inputs agree on them.
MATCHING_GLOBAL_ATTRS = ("scenario", "baseyear")

# Values of 'scenario' (in any case) that mean the module doesn't depend on
# one, such as vertical land motion. They count as not recorded.
SCENARIO_NOT_APPLICABLE = ("na", "n/a")


def to_internal_names(ds: xr.Dataset) -> xr.Dataset:
    """
    Renames the legacy dimensions 'samples', 'years' and 'locations' to
    'sample', 'year' and 'location', where present.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset as read from a component file.

    Returns
    -------
    xr.Dataset
        Dataset using the internal dimension names.
    """
    return ds.rename(
        {
            k: v
            for k, v in LEGACY_TO_INTERNAL_NAMES.items()
            if k in ds.dims or k in ds.variables
        }
    )


def to_legacy_layout(ds: xr.Dataset) -> xr.Dataset:
    """
    Converts a totaled dataset to the layout facts-total writes: renames
    'sample', 'year' and 'location' back to 'samples', 'years' and 'locations'.
    A GMSL total, which has no location, gets the legacy GMSL placeholders: a
    single location of -1, and lat and lon of inf.

    This is the only place that knows the output layout, so a change to the
    output (release 2) only changes this function.

    Parameters
    ----------
    ds : xr.Dataset
        Totaled dataset using the internal dimension names.

    Returns
    -------
    xr.Dataset
        Dataset using the legacy dimension names.
    """
    if "location" not in ds["sea_level_change"].dims:
        ds = ds.expand_dims(location=[GLOBAL_LOCATION])
        ds["sea_level_change"] = ds["sea_level_change"].transpose(*RSL_DIMS)
        placeholder = np.array([GMSL_PLACEHOLDER_LAT_LON], dtype="float32")
        ds["lat"] = ("location", placeholder)
        ds["lon"] = ("location", placeholder.copy())
    return ds.rename(
        {
            v: k
            for k, v in LEGACY_TO_INTERNAL_NAMES.items()
            if v in ds.dims or v in ds.variables
        }
    )


def recorded_attrs(component: ComponentFile) -> Dict[str, object]:
    """
    The MATCHING_GLOBAL_ATTRS a file records. A 'scenario' of 'NA' or 'N/A'
    counts as not recorded.
    """
    attrs = component.ds.attrs
    recorded = {name: attrs[name] for name in MATCHING_GLOBAL_ATTRS if name in attrs}
    if str(recorded.get("scenario")).strip().lower() in SCENARIO_NOT_APPLICABLE:
        del recorded["scenario"]
    return recorded


def _facts_total_version() -> str:
    try:
        return version("facts-total")
    except PackageNotFoundError:  # running from a source tree, not installed
        return "unknown"


def _history(components: List[ComponentFile], workflow_name: str) -> str:
    """
    The total's 'history': a new facts-total entry first, then each input's
    history in input order, every line prefixed with the input's path. Notes
    each input that doesn't record 'scenario' or 'baseyear', because the total
    may carry a value that input never confirmed.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        f"{now}: facts-total {_facts_total_version()} totaled "
        f"{len(components)} files (workflow {workflow_name})"
    ]
    for c in components:
        history = str(c.ds.attrs.get("history", "")).strip()
        lines.extend(
            f"[{c.path}] {line}"
            for line in (history or "(no history recorded)").splitlines()
        )
        lines.extend(
            f"[{c.path}] (no {name} recorded)"
            for name in MATCHING_GLOBAL_ATTRS
            if name not in recorded_attrs(c)
        )
    return "\n".join(lines)


def output_attrs(
    components: List[ComponentFile], workflow_name: str
) -> Dict[str, object]:
    """
    The total's global attributes. facts-total sets them itself rather than
    copying any input's, so the output doesn't carry one input's 'title',
    'Conventions' or other metadata.

    Parameters
    ----------
    components : list of ComponentFile
        The files being totaled, in input order, after the checks have passed
        (so they are all GMSL or all RSL, and agree on 'scenario' and
        'baseyear').
    workflow_name : str
        The workflow name, as passed to --name.

    Returns
    -------
    dict
        'title', 'source' and 'history', plus 'scenario' and 'baseyear' when
        any input records them. Nothing else: 'Conventions' is left out until
        the output is checked against a CF version.
    """
    kind = "global mean" if is_global(components[0]) else "relative"
    attrs: Dict[str, object] = {
        "title": f"Total {kind} sea-level change from {len(components)} component files",
        "source": "FACTS2: Post-processing total among available contributors: "
        + ",".join(c.path for c in components),
        "history": _history(components, workflow_name),
    }
    # The checks make sure files agree, so the order doesn't matter.
    for c in components:
        attrs.update(recorded_attrs(c))
    return attrs


def normalize_slc_dim_order(ds: xr.Dataset) -> xr.Dataset:
    """
    Transposes the 'sea_level_change' variable of a dataset to the internal
    dimension order: GMSL_DIMS, or RSL_DIMS if it has a location.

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
        ..., *RSL_DIMS, missing_dims="ignore"
    )
    return ds


def input_layout(ds: xr.Dataset) -> Optional[str]:
    """
    Names the layout of 'sea_level_change' in a dataset that uses the internal
    dimension names: "new_gmsl", "legacy_gmsl" or "rsl" (new or legacy), or
    None if it isn't an accepted layout. Dimension order doesn't matter.
    """
    dims = set(ds["sea_level_change"].dims)
    if dims == set(GMSL_DIMS + NEW_GMSL_EXTRA_DIMS):
        return "new_gmsl"
    if dims == set(RSL_DIMS):
        locations = ds["location"].values
        if len(locations) == 1 and locations[0] in (GLOBAL_LOCATION, np.inf):
            return "legacy_gmsl"
        return "rsl"
    return None


def to_internal_layout(component: ComponentFile) -> ComponentFile:
    """
    Converts a component file that uses the internal dimension names to an
    internal layout:

    - A new-layout GMSL file is summed over 'budget_term' and 'source_region'
      to (sample, year). Its (budget_term, source_region) pairs are kept in
      `ComponentFile.budget_terms`.
    - A legacy GMSL file loses its placeholder location, lat and lon, to
      (sample, year).
    - An RSL file keeps its layout, (sample, year, location).

    'sea_level_change' is cast to float64 and put in the internal dimension
    order. Check the layout first, with `facts_total.checks.check_input_layouts`.

    Raises
    ------
    WorkflowTotalerError
        If 'sea_level_change' isn't in an accepted layout.
    """
    ds = component.ds
    layout = input_layout(ds)
    pairs: tuple = ()

    if layout == "new_gmsl":
        pairs = tuple(
            (str(term), str(region))
            for term in ds["budget_term"].values
            for region in ds["source_region"].values
        )
        # skipna=False: NaN within one module's output isn't deliberate.
        slc = ds["sea_level_change"].sum(
            dim=list(NEW_GMSL_EXTRA_DIMS), skipna=False, keep_attrs=True
        )
        ds = ds.drop_dims(list(NEW_GMSL_EXTRA_DIMS)).assign(sea_level_change=slc)
        ds = ds.drop_vars(["lat", "lon"], errors="ignore")
    elif layout == "legacy_gmsl":
        ds = ds.isel(location=0, drop=True)
        ds = ds.drop_vars(["lat", "lon"], errors="ignore")
    elif layout is None:
        raise WorkflowTotalerError(
            f"sea_level_change in {component.path} has dimensions "
            f"{ds['sea_level_change'].dims}, which isn't an accepted layout. "
            f"Accepted layouts: {ACCEPTED_LAYOUTS}."
        )

    order = RSL_DIMS if "location" in ds["sea_level_change"].dims else GMSL_DIMS
    ds["sea_level_change"] = ds["sea_level_change"].astype("float64").transpose(*order)
    return ComponentFile(path=component.path, ds=ds, budget_terms=pairs)


def is_global(component: ComponentFile) -> bool:
    """A file in an internal layout is GMSL (global) if it has no location."""
    return "location" not in component.ds["sea_level_change"].dims


def years_in_range(
    component: ComponentFile, pyear_start: int, pyear_end: int
) -> np.ndarray:
    """
    Extracts the years from a ComponentFile's dataset that fall within the specified range.

    Parameters
    ----------
    component : ComponentFile
        A ComponentFile object containing the dataset with a 'year' coordinate.
    pyear_start : int
        First year in the specified range.
    pyear_end : int
        Last year in the specified range.

    Returns
    -------
    np.ndarray
        Array of years within the specified range.
    """
    years = component.ds["year"].values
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
    Subsets each file to the pyear range, and to the years and (RSL files)
    locations that every file has, so that the files line up exactly, and puts
    'sea_level_change' in the internal dimension order. Takes files in an
    internal layout. Call `facts_total.checks.check_inputs` first: it reports
    anything this drops.
    """
    selection = {
        "year": common_values(
            [years_in_range(c, pyear_start, pyear_end) for c in components]
        )
    }
    if not any(is_global(c) for c in components):
        selection["location"] = common_values(
            [c.ds["location"].values for c in components]
        )
    return [
        ComponentFile(
            path=c.path,
            ds=normalize_slc_dim_order(c.ds.sel(selection)),
            budget_terms=c.budget_terms,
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
        # Don't carry the first file's attributes. total_and_write sets the
        # total's global attributes, from output_attrs.
        combine_attrs="drop",
    )


def format_projections(combined_ds: xr.Dataset) -> xr.Dataset:
    """
    Prepares the combined projections dataset for totaling.

    For an RSL total, casts 'lat' and 'lon' to float32 and keeps them along
    'location' only, taking their values from the first file, and puts
    'sea_level_change' in the internal dimension order.

    Parameters
    ----------
    combined_ds : xr.Dataset
        Combined projections dataset, as returned by `combine_components`. It must
        have a 'file' dimension and a 'sea_level_change' variable with the
        dimensions in GMSL_DIMS or RSL_DIMS. An RSL dataset must also have 'lat'
        and 'lon' variables along 'file' and 'location'.

    Returns
    -------
    xr.Dataset
        Dataset with (RSL) 'lat' and 'lon' along 'location' only, and
        'sea_level_change' in the internal dimension order, still with the
        'file' dimension.

    Raises
    ------
    WorkflowTotalerError
        If 'sea_level_change' doesn't have the dimensions in GMSL_DIMS or
        RSL_DIMS after reordering.
    """
    # format la/lon variables (want them to exist along location dim only, not
    # files). GMSL totals have no location, lat or lon.
    if "location" in combined_ds["sea_level_change"].dims:
        if "location" not in combined_ds.coords:
            combined_ds = combined_ds.set_coords("location")
        combined_ds = combined_ds.set_coords(["lat", "lon"])
        coord_ls = ["lat", "lon"]
        for coord in coord_ls:
            combined_ds[coord] = combined_ds[coord].astype("float32")
            combined_ds[coord].load()

        # detach lat lon from file dim
        lat_keep = combined_ds.lat.isel(file=0)
        lon_keep = combined_ds.lon.isel(file=0)
        combined_ds = combined_ds.assign_coords(
            lat=("location", lat_keep.values), lon=("location", lon_keep.values)
        )
        combined_ds = combined_ds.reset_coords(["lat", "lon"])

    # Normalize dimension order
    combined_ds = normalize_slc_dim_order(combined_ds)

    # check that order is correct
    dim_order = tuple(d for d in combined_ds["sea_level_change"].dims if d != "file")
    if dim_order not in (GMSL_DIMS, RSL_DIMS):
        raise WorkflowTotalerError(
            f"Received ds with dims in following order: {dim_order}, expected "
            f"{GMSL_DIMS} or {RSL_DIMS}"
        )
    return combined_ds


def total_projections(ds: xr.Dataset, workflow_name: str) -> xr.Dataset:
    """
    Sums over 'file' and sets the attributes of 'sea_level_change'. The global
    attributes are set separately, by `output_attrs`.
    """
    ds = ds.sum(dim="file")

    # Define missing value for netCDFs
    nc_missing_value = np.nan
    ds["sea_level_change"].attrs = {
        "units": "mm",
        "missing_value": nc_missing_value,
        "workflow_name": workflow_name,
    }
    return ds
