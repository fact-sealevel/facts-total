from typing import List

import click
from facts_total.checks import Finding, errors, warnings
from facts_total.service import (
    load_and_check,
    total_and_write,
)
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def report_findings(findings: List[Finding]) -> None:
    """
    Logs each warning, then stops with every error, if there are any.

    Raises
    ------
    click.ClickException
        Listing every error. Click prints the message without a traceback and
        exits with code 1.
    """
    for found in warnings(findings):
        logger.warning("\n ⚠️ ⚠️ Warning ⚠️ ⚠️: \n%s", found.message)

    found_errors = errors(findings)
    if found_errors:
        raise click.ClickException(
            f"facts-total can't total these files ({len(found_errors)} "
            "error(s)):\n" + "\n".join(f"- {f.message}" for f in found_errors)
        )


@click.command()
@click.option(
    "--name",
    type=str,
    default="my_workflow_name",
    show_default=True,
    required=True,
    help="Name of the workflow being totaled.",
)
@click.option(
    "--item",
    multiple=True,
    required=True,
    help="Paths to component-level projection netcdf files to be totaled.",
)
@click.option(
    "--pyear-start",
    type=int,
    required=True,
    help="Enter the pyear-start value used for the individual modules. If modules used different pyear-start values, enter the one you would like used for the totaled output.",
)
@click.option(
    "--pyear-end",
    type=int,
    required=True,
    help="Enter the pyear-end value used for the individual modules. If modules used different pyear-end values, enter the one you would like used for the totaled output.",
)
@click.option(
    "--pyear-step",
    type=int,
    required=True,
    help="Enter the pyear-step value used for the individual modules. If modules used different pyear-step values, enter the one you would like used for the totaled output.",
)
@click.option(
    "--output-path",
    type=str,
    required=True,
    help="Path to write totaled projections netcdf file.",
)
def main(name, item, output_path, pyear_start, pyear_end, pyear_step):
    click.echo("Hello from FACTS totaling (testing)!")

    components, findings = load_and_check(
        paths=item,
        pyear_start=pyear_start,
        pyear_end=pyear_end,
        pyear_step=pyear_step,
    )
    report_findings(findings)

    total_and_write(
        components,
        name=name,
        pyear_start=pyear_start,
        pyear_end=pyear_end,
        output_path=output_path,
    )
