import logging
import os
from typing import List

import xarray as xr

from facts_total.checks import Finding, check_inputs, errors, warnings
from facts_total.core import (
    WorkflowTotalerError,
    combine_components,
    format_projections,
    select_common_coords,
    total_projections,
)
from facts_total.io import (
    read_component,
    write_totaled_projections,
)

logger = logging.getLogger(__name__)


def item_tuple_to_list(items: tuple) -> list:
    return list(items)


def _act_on_findings(findings: List[Finding]) -> None:
    """Logs each warning, then raises if any finding is an error."""
    for found in warnings(findings):
        logger.warning("\n ⚠️ ⚠️ Warning ⚠️ ⚠️: \n%s", found.message)
    found_errors = errors(findings)
    if found_errors:
        raise WorkflowTotalerError("\n".join(f.message for f in found_errors))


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
        Listing every error, if the files can't be totaled together (see
        `facts_total.checks.check_inputs`). Warnings are logged.
    """
    # Paths are made absolute, as open_mfdataset did in 0.2.1, so the 'file'
    # coordinate and the 'source' attribute record the same paths however the
    # files were passed.
    components = [read_component(os.path.abspath(str(path))) for path in paths_list]
    _act_on_findings(check_inputs(components, pyear_start, pyear_end, pyear_step))
    components = select_common_coords(components, pyear_start, pyear_end)
    return combine_components(components)


def run_facts_total(
    name,
    item,
    output_path,
    pyear_start,
    pyear_end,
    pyear_step,
) -> None:
    # Make list of input paths
    paths_list = item_tuple_to_list(items=item)

    # Get ds of combined projections
    projections_ds = get_projections(
        paths_list=paths_list,
        pyear_start=pyear_start,
        pyear_end=pyear_end,
        pyear_step=pyear_step,
    )
    # format projections
    formatted_projections = format_projections(combined_ds=projections_ds)

    # Total projections
    totaled_projections = total_projections(formatted_projections, workflow_name=name)

    # write projections
    write_totaled_projections(outpath=output_path, totaled_ds=totaled_projections)
