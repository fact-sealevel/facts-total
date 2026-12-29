"""
Checks that component files can be totaled together.

Each rule is a function that takes a `CheckContext` and returns a list of
`Finding`s. Rules don't raise or log, and don't decide how serious a finding
is: `POLICY` does. `check_inputs` runs the rules and returns every finding;
the caller (the CLI) decides what to do with them.
"""

from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import Callable, Dict, List, Tuple

import numpy as np

from facts_total.core import (
    CANONICAL_COORD_ORDER,
    common_values,
    is_global,
    with_global_location,
    years_in_range,
)
from facts_total.io import ComponentFile

# Global attributes that must agree between files when they're present.
MATCHING_GLOBAL_ATTRS = ("scenario", "baseyear")

# Units that sea_level_change may declare.
ACCEPTED_UNITS = "mm"


class Level(Enum):
    ERROR = "error"
    WARNING = "warning"


# How serious each rule's findings are. This is the only place that decides
# what facts-total refuses (ERROR) and what it only warns about (WARNING).
#
# Warnings about years and locations are safe because select_common_coords
# then totals only the years and locations every file has. There is no such
# selection for samples: making "samples-match" a warning would sum different
# samples, which is statistically invalid.
POLICY: Dict[str, Level] = {
    # Structural: the other rules can't run unless these pass.
    "layout": Level.ERROR,
    "years-in-range": Level.ERROR,
    # Each file.
    "pyear-range": Level.WARNING,
    "year-step-uniform": Level.WARNING,
    "year-step-matches": Level.WARNING,
    "units": Level.WARNING,
    # Between files.
    "global-local-mix": Level.ERROR,
    "samples-match": Level.ERROR,
    "common-years": Level.ERROR,
    "years-match": Level.WARNING,
    "common-locations": Level.ERROR,
    "locations-match": Level.WARNING,
    "lat-lon-match": Level.WARNING,
    "attrs-match": Level.ERROR,
    "attrs-recorded": Level.WARNING,
}

# Rules that must stay errors: with no layout, no years in range, or nothing
# in common, there is nothing to total.
FIXED_ERRORS = frozenset(
    {"layout", "years-in-range", "common-years", "common-locations"}
)


@dataclass(frozen=True)
class Finding:
    """Something a rule found. `level` comes from `POLICY`."""

    rule: str
    message: str
    paths: Tuple[str, ...]
    level: Level


def finding(rule: str, message: str, *paths: str) -> Finding:
    return Finding(rule=rule, message=message, paths=paths, level=POLICY[rule])


def errors(findings: List[Finding]) -> List[Finding]:
    return [f for f in findings if f.level is Level.ERROR]


def warnings(findings: List[Finding]) -> List[Finding]:
    return [f for f in findings if f.level is Level.WARNING]


def _describe_values(values: np.ndarray) -> str:
    if len(values) == 0:
        return "no values"
    return f"{len(values)} values, {values[0]} to {values[-1]}"


def _describe_each(values: Dict[str, np.ndarray]) -> str:
    return "; ".join(f"{p}: {_describe_values(v)}" for p, v in values.items())


class CheckContext:
    """
    The inputs to the rules, and values several rules need. The derived values
    are computed when first used, so the structural rules can run before
    anything reads 'years'.
    """

    def __init__(
        self,
        components: List[ComponentFile],
        pyear_start: int,
        pyear_end: int,
        pyear_step: int,
    ):
        self.components = components
        self.pyear_start = pyear_start
        self.pyear_end = pyear_end
        self.pyear_step = pyear_step

    @cached_property
    def years(self) -> Dict[str, np.ndarray]:
        """Each file's years within the pyear range."""
        return {
            c.path: years_in_range(c, self.pyear_start, self.pyear_end)
            for c in self.components
        }

    @cached_property
    def common_years(self) -> np.ndarray:
        return common_values(list(self.years.values()))

    @cached_property
    def locations(self) -> Dict[str, np.ndarray]:
        """Each file's locations, with -1 for every global file."""
        return {
            c.path: with_global_location(c).ds["locations"].values
            for c in self.components
        }

    @cached_property
    def common_locations(self) -> np.ndarray:
        return common_values(list(self.locations.values()))

    @cached_property
    def global_paths(self) -> List[str]:
        return [c.path for c in self.components if is_global(c)]

    @cached_property
    def local_paths(self) -> List[str]:
        return [c.path for c in self.components if not is_global(c)]


Rule = Callable[[CheckContext], List[Finding]]


# --- Structural rules ---------------------------------------------------------


def check_layout(ctx: CheckContext) -> List[Finding]:
    """'sea_level_change' has the 'samples', 'years' and 'locations' dims."""
    found = []
    for c in ctx.components:
        dims = c.ds["sea_level_change"].dims
        if not set(CANONICAL_COORD_ORDER) <= set(dims):
            found.append(
                finding(
                    "layout",
                    f"sea_level_change in {c.path} has dimensions {dims}; "
                    f"expected {CANONICAL_COORD_ORDER}.",
                    c.path,
                )
            )
    return found


def check_years_in_range(ctx: CheckContext) -> List[Finding]:
    """Each file has at least one year in the pyear range."""
    return [
        finding(
            "years-in-range",
            f"{path} has no years between pyear-start ({ctx.pyear_start}) and "
            f"pyear-end ({ctx.pyear_end}).",
            path,
        )
        for path, years in ctx.years.items()
        if len(years) == 0
    ]


# --- Each file ------------------------------------------------------------------


def check_pyear_range(ctx: CheckContext) -> List[Finding]:
    """A file's years match the pyear range (otherwise it is subset)."""
    found = []
    for c in ctx.components:
        years = c.ds["years"].values
        if years.min() != ctx.pyear_start or years.max() != ctx.pyear_end:
            found.append(
                finding(
                    "pyear-range",
                    f"{c.path} has years from {years.min()} to {years.max()}, "
                    f"which does not match the provided pyear-start "
                    f"({ctx.pyear_start}) and pyear-end ({ctx.pyear_end}). "
                    "Subsetting it to the provided pyear values.",
                    c.path,
                )
            )
    return found


def check_year_step_uniform(ctx: CheckContext) -> List[Finding]:
    """A file's year steps are uniform within the pyear range."""
    found = []
    for path, years in ctx.years.items():
        steps = np.unique(np.diff(years))
        if len(steps) > 1:
            found.append(
                finding(
                    "year-step-uniform",
                    f"Year steps in {path} are not uniform: {steps}",
                    path,
                )
            )
    return found


def check_year_step_matches(ctx: CheckContext) -> List[Finding]:
    """A file's year step equals pyear-step."""
    found = []
    for path, years in ctx.years.items():
        steps = np.unique(np.diff(years))
        if len(steps) == 1 and steps[0] != ctx.pyear_step:
            found.append(
                finding(
                    "year-step-matches",
                    f"{path} has a year step of {steps[0]}, which does not match "
                    f"the provided pyear-step ({ctx.pyear_step}). Check that you "
                    "did not make a mistake specifying the totaling command or "
                    "the individual modules.",
                    path,
                )
            )
    return found


def check_units(ctx: CheckContext) -> List[Finding]:
    """'sea_level_change' declares units of mm, or none."""
    found = []
    for c in ctx.components:
        units = c.ds["sea_level_change"].attrs.get("units")
        if units is not None and units != ACCEPTED_UNITS:
            found.append(
                finding(
                    "units",
                    f"sea_level_change in {c.path} has units '{units}', not "
                    f"'{ACCEPTED_UNITS}'. Its values are added as they are, and "
                    f"the total is labelled '{ACCEPTED_UNITS}'.",
                    c.path,
                )
            )
    return found


# --- Between files ----------------------------------------------------------------


def check_global_local_mix(ctx: CheckContext) -> List[Finding]:
    """Global and local files aren't mixed."""
    if not (ctx.global_paths and ctx.local_paths):
        return []
    return [
        finding(
            "global-local-mix",
            "Global (locations = -1 or inf) and local files can't be totaled "
            f"together. Global: {ctx.global_paths}. Local: {ctx.local_paths}.",
            *ctx.global_paths,
            *ctx.local_paths,
        )
    ]


def check_samples_match(ctx: CheckContext) -> List[Finding]:
    """Every file has the same samples as the first."""
    first, *rest = ctx.components
    found = []
    for other in rest:
        first_values = first.ds["samples"].values
        other_values = other.ds["samples"].values
        if not np.array_equal(first_values, other_values):
            found.append(
                finding(
                    "samples-match",
                    f"'samples' differs between {first.path} "
                    f"({_describe_values(first_values)}) and {other.path} "
                    f"({_describe_values(other_values)}). Files must have the "
                    "same samples to be totaled.",
                    first.path,
                    other.path,
                )
            )
    return found


def check_common_years(ctx: CheckContext) -> List[Finding]:
    """The files have at least one year in common."""
    if len(ctx.common_years) > 0:
        return []
    return [
        finding(
            "common-years",
            "The files have no years in common between pyear-start "
            f"({ctx.pyear_start}) and pyear-end ({ctx.pyear_end}): "
            + _describe_each(ctx.years),
            *ctx.years,
        )
    ]


def check_years_match(ctx: CheckContext) -> List[Finding]:
    """Every file has the same years (otherwise only common years are totaled)."""
    common = ctx.common_years
    if len(common) == 0 or all(len(y) == len(common) for y in ctx.years.values()):
        return []
    return [
        finding(
            "years-match",
            f"Years differ between files, so only the {len(common)} years they "
            f"have in common ({common[0]} to {common[-1]}) are totaled. Years in "
            "each file: " + _describe_each(ctx.years),
            *ctx.years,
        )
    ]


def check_common_locations(ctx: CheckContext) -> List[Finding]:
    """The files have at least one location in common."""
    if len(ctx.common_locations) > 0:
        return []
    return [
        finding(
            "common-locations",
            "The files have no locations in common: " + _describe_each(ctx.locations),
            *ctx.locations,
        )
    ]


def check_locations_match(ctx: CheckContext) -> List[Finding]:
    """Every file has the same locations (otherwise only common ones are totaled)."""
    common = ctx.common_locations
    if len(common) == 0 or all(len(v) == len(common) for v in ctx.locations.values()):
        return []
    return [
        finding(
            "locations-match",
            f"Locations differ between files, so only the {len(common)} locations "
            "they have in common are totaled. Locations in each file: "
            + _describe_each(ctx.locations),
            *ctx.locations,
        )
    ]


def check_lat_lon_match(ctx: CheckContext) -> List[Finding]:
    """Local files agree on 'lat' and 'lon' at their common locations."""
    if ctx.global_paths or len(ctx.common_locations) == 0:
        return []
    first, *rest = ctx.components
    found = []
    for other in rest:
        for coord in ("lat", "lon"):
            if coord not in first.ds or coord not in other.ds:
                continue
            first_values = first.ds[coord].sel(locations=ctx.common_locations)
            other_values = other.ds[coord].sel(locations=ctx.common_locations)
            if not np.array_equal(
                first_values.values, other_values.values, equal_nan=True
            ):
                found.append(
                    finding(
                        "lat-lon-match",
                        f"'{coord}' differs between {first.path} and {other.path} "
                        f"for the same locations. The total uses the values from "
                        f"{first.path}.",
                        first.path,
                        other.path,
                    )
                )
    return found


def check_attrs_match(ctx: CheckContext) -> List[Finding]:
    """Files that record 'scenario' or 'baseyear' record the same value."""
    found = []
    for attr in MATCHING_GLOBAL_ATTRS:
        recorded = {
            c.path: c.ds.attrs[attr] for c in ctx.components if attr in c.ds.attrs
        }
        if len({str(v) for v in recorded.values()}) > 1:
            found.append(
                finding(
                    "attrs-match",
                    f"Files record different values of '{attr}': {recorded}",
                    *recorded,
                )
            )
    return found


def check_attrs_recorded(ctx: CheckContext) -> List[Finding]:
    """Every file records 'scenario' and 'baseyear'."""
    found = []
    for attr in MATCHING_GLOBAL_ATTRS:
        missing = [c.path for c in ctx.components if attr not in c.ds.attrs]
        if missing:
            found.append(
                finding(
                    "attrs-recorded",
                    f"These files don't record '{attr}', so it can't be checked "
                    f"against the other files: {missing}",
                    *missing,
                )
            )
    return found


# Run in order; check_inputs stops after the first that finds anything.
STRUCTURAL_RULES: List[Rule] = [check_layout, check_years_in_range]

# Run only if every structural rule passed; all of them run.
RULES: List[Rule] = [
    check_pyear_range,
    check_year_step_uniform,
    check_year_step_matches,
    check_units,
    check_global_local_mix,
    check_samples_match,
    check_common_years,
    check_years_match,
    check_common_locations,
    check_locations_match,
    check_lat_lon_match,
    check_attrs_match,
    check_attrs_recorded,
]


def check_inputs(
    components: List[ComponentFile],
    pyear_start: int,
    pyear_end: int,
    pyear_step: int,
) -> List[Finding]:
    """
    Checks that component files can be totaled together, and returns what it
    found. Doesn't raise, log or change the files.

    Parameters
    ----------
    components : list of ComponentFile
        Files as returned by `facts_total.io.read_component`.
    pyear_start : int
        First year to total. Files are subset to it.
    pyear_end : int
        Last year to total. Files are subset to it.
    pyear_step : int
        Expected step between years. Only used for a warning.

    Returns
    -------
    list of Finding
        Every finding, in rule order, each with its level from `POLICY`. If a
        structural rule (`STRUCTURAL_RULES`) finds anything, only its findings
        are returned, because the other rules can't run.
    """
    ctx = CheckContext(components, pyear_start, pyear_end, pyear_step)
    for rule in STRUCTURAL_RULES:
        found = rule(ctx)
        if found:
            return found
    return [f for rule in RULES for f in rule(ctx)]
