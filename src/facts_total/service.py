import os
from typing import Iterable, List, Tuple

from facts_total.checks import Finding, check_input_layouts, check_inputs
from facts_total.core import (
    combine_components,
    format_projections,
    output_attrs,
    select_common_coords,
    to_internal_layout,
    to_internal_names,
    to_legacy_layout,
    total_projections,
)
from facts_total.io import (
    ComponentFile,
    read_component,
    write_totaled_projections,
)


def item_tuple_to_list(items: tuple) -> list:
    return list(items)


def load_and_check(
    paths: Iterable[str], pyear_start: int, pyear_end: int, pyear_step: int
) -> Tuple[List[ComponentFile], List[Finding]]:
    """
    Reads the component files, converts them to an internal layout and checks
    that they can be totaled together.

    Each file's dimensions are renamed to the internal names
    (`facts_total.core.to_internal_names`) and its layout is checked. If every
    layout is accepted, the files are converted
    (`facts_total.core.to_internal_layout`) and checked against each other;
    otherwise only the layout findings are returned.

    Doesn't raise for problems with the inputs: they are returned as findings,
    and the caller decides what to do with them. Only pass the components to
    `total_and_write` if no finding is an error.

    Returns
    -------
    components : list of ComponentFile
        The files as read.
    findings : list of facts_total.checks.Finding
        Everything the checks found.
    """
    # Paths are made absolute, as open_mfdataset did in 0.2.1, so the 'file'
    # coordinate and the 'source' attribute record the same paths however the
    # files were passed.
    components = [
        read_component(os.path.abspath(str(path)))
        for path in item_tuple_to_list(items=tuple(paths))
    ]
    components = [
        ComponentFile(path=c.path, ds=to_internal_names(c.ds)) for c in components
    ]
    layout_findings = check_input_layouts(components)
    if layout_findings:
        return components, layout_findings

    components = [to_internal_layout(c) for c in components]
    findings = check_inputs(components, pyear_start, pyear_end, pyear_step)
    return components, findings


def total_and_write(
    components: List[ComponentFile],
    name: str,
    pyear_start: int,
    pyear_end: int,
    output_path: str,
) -> None:
    """
    Totals component files that passed `load_and_check` without errors, and
    writes the total to `output_path`. Only the years and locations every file
    has are totaled.
    """
    components = select_common_coords(components, pyear_start, pyear_end)
    projections_ds = combine_components(components)

    # format projections
    formatted_projections = format_projections(combined_ds=projections_ds)

    # Total projections
    totaled_projections = total_projections(formatted_projections, workflow_name=name)
    totaled_projections.attrs = output_attrs(components, workflow_name=name)

    # write projections in the output layout
    write_totaled_projections(
        outpath=output_path, totaled_ds=to_legacy_layout(totaled_projections)
    )
