"""Tests of the input checks. Components are built in memory: no files."""

import numpy as np
import pytest
import xarray as xr

from facts_total.checks import (
    FIXED_ERRORS,
    POLICY,
    RULES,
    CheckContext,
    Level,
    check_attrs_match,
    check_attrs_recorded,
    check_common_locations,
    check_common_years,
    check_global_local_mix,
    check_inputs,
    check_lat_lon_match,
    check_input_layouts,
    check_locations_match,
    check_pyear_range,
    check_samples_match,
    check_units,
    check_year_step_matches,
    check_years_match,
    errors,
    warnings,
)
from facts_total.core import to_internal_names
from facts_total.io import ComponentFile

from helpers import (
    YEARS,
    make_component,
    make_component_dataset,
    make_new_gmsl_dataset,
)

ATTRS = {"scenario": "ssp245", "baseyear": 2005}


def ctx(*components, pyear_start=2020, pyear_end=2160, pyear_step=10):
    return CheckContext(list(components), pyear_start, pyear_end, pyear_step)


def two(first=None, second=None, **common):
    """Two in-memory components, a.nc and b.nc, sharing `common` settings."""
    return (
        make_component("a.nc", **{**common, **(first or {})}),
        make_component("b.nc", **{**common, **(second or {})}),
    )


def rules(findings):
    return [f.rule for f in findings]


# --- Policy -----------------------------------------------------------------


def test_fixed_errors_are_errors_in_policy():
    for rule in FIXED_ERRORS:
        assert POLICY[rule] is Level.ERROR


def test_findings_take_their_level_from_policy(monkeypatch):
    components = two(second={"units": "m"})
    assert check_units(ctx(*components))[0].level is Level.WARNING

    monkeypatch.setitem(POLICY, "units", Level.ERROR)

    assert check_units(ctx(*components))[0].level is Level.ERROR


def test_every_rule_runs_on_clean_inputs_without_findings():
    components = two(attrs=ATTRS, lat=[10.0], lon=[5.0], units="mm")
    for rule in RULES:
        assert rule(ctx(*components)) == [], rule.__name__


# --- check_inputs -----------------------------------------------------------


def test_check_inputs_returns_nothing_for_clean_inputs():
    assert check_inputs(list(two(attrs=ATTRS)), 2020, 2160, 10) == []


def test_check_inputs_returns_every_problem_at_once():
    components = two(
        first={"n_samples": 5, "attrs": {"scenario": "ssp245"}},
        second={"n_samples": 3, "attrs": {"scenario": "ssp585"}, "units": "m"},
    )

    findings = check_inputs(list(components), 2020, 2160, 10)

    assert set(rules(errors(findings))) == {"samples-match", "attrs-match"}
    assert set(rules(warnings(findings))) == {"units", "attrs-recorded"}


# --- Layouts (before conversion) --------------------------------------------


def as_read(path, ds):
    """A component as read and renamed, before conversion to an internal layout."""
    return ComponentFile(path, to_internal_names(ds))


@pytest.mark.parametrize("reverse_dims", [False, True])
@pytest.mark.parametrize("new", [True, False])
def test_input_layouts_accepts_each_layout_in_any_dim_order(new, reverse_dims):
    dims = ("years", "samples", "locations")
    rsl = make_component_dataset(dim_order=dims[::-1] if reverse_dims else dims)
    gmsl_dims = ("sample", "year", "budget_term", "source_region")
    gmsl = make_new_gmsl_dataset(
        dim_order=gmsl_dims[::-1] if reverse_dims else gmsl_dims
    )
    legacy_gmsl = make_component_dataset(locations=(-1,))
    components = [as_read("rsl.nc", rsl), as_read("legacy_gmsl.nc", legacy_gmsl)]
    if new:
        components.append(as_read("gmsl.nc", gmsl))

    assert check_input_layouts(components) == []


@pytest.mark.parametrize(
    "dims, shape",
    [
        (("sample", "year"), (3, len(YEARS))),
        (("sample", "year", "scenario"), (3, len(YEARS), 2)),
        (("sample", "year", "location", "budget_term"), (3, len(YEARS), 1, 1)),
    ],
)
def test_input_layouts_flags_other_layouts_naming_file_and_dims(dims, shape):
    ds = xr.Dataset(
        {"sea_level_change": (dims, np.ones(shape))},
        coords={"sample": np.arange(3), "year": YEARS},
    )

    [found] = check_input_layouts([as_read("odd.nc", ds)])

    assert found.rule == "dataset-layout" and found.level is Level.ERROR
    assert "isn't an accepted layout" in found.message
    assert "odd.nc" in found.message and dims[-1] in found.message


# --- Each file ----------------------------------------------------------------


def test_pyear_range_warns_when_file_extends_beyond_range():
    component = make_component(years=list(range(2010, 2171, 10)))

    [found] = check_pyear_range(ctx(component))

    assert found.level is Level.WARNING and "does not match" in found.message


def test_uneven_years_shared_by_every_file_give_no_year_findings():
    # They total correctly; years-match would report them if files differed.
    components = two(years=[2020, 2030, 2050])

    findings = check_inputs(list(components), 2020, 2050, 10)

    assert [f for f in findings if f.rule != "attrs-recorded"] == []


def test_year_step_matches_warns_when_step_differs_from_pyear_step():
    component = make_component("b.nc", years=list(range(2020, 2161, 5)))

    [found] = check_year_step_matches(ctx(component))

    assert found.level is Level.WARNING
    assert "year step of 5" in found.message and found.paths == ("b.nc",)


def test_units_warns_on_units_other_than_mm():
    [found] = check_units(ctx(*two(first={"units": "mm"}, second={"units": "m"})))

    assert found.level is Level.WARNING
    assert "units 'm'" in found.message and found.paths == ("b.nc",)


def test_units_accepts_mm_or_missing_units():
    assert check_units(ctx(*two(first={"units": "mm"}))) == []


# --- Between files ------------------------------------------------------------


@pytest.mark.parametrize("placeholder", [-1, np.inf])
def test_global_local_mix_flags_either_placeholder(placeholder):
    components = two(first={"locations": (placeholder,)}, second={"locations": (12,)})

    [found] = check_global_local_mix(ctx(*components))

    assert found.level is Level.ERROR
    assert found.paths == ("a.nc", "b.nc")


def test_global_local_mix_is_the_only_location_error():
    # They never share a location; common-locations doesn't report it again.
    components = two(first={"locations": (-1,)}, second={"locations": (12,)})

    findings = check_inputs(list(components), 2020, 2160, 10)

    assert rules(errors(findings)) == ["global-local-mix"]


def test_legacy_gmsl_files_using_minus_one_and_inf_are_both_global():
    components = two(first={"locations": (-1,)}, second={"locations": (np.inf,)})
    context = ctx(*components)

    assert check_global_local_mix(context) == []
    assert check_common_locations(context) == []
    assert check_locations_match(context) == []


def test_samples_match_flags_different_samples():
    # On 0.2.1 this gave [2, 2, 2, 1, 1] along samples without an error.
    components = two(first={"n_samples": 5}, second={"n_samples": 3})

    [found] = check_samples_match(ctx(*components))

    assert found.level is Level.ERROR
    assert "'sample' differs" in found.message
    assert found.paths == ("a.nc", "b.nc")


def test_common_years_flags_files_with_no_years_in_common():
    components = two(first={"years": [2020, 2030]}, second={"years": [2040, 2050]})
    context = ctx(*components, pyear_end=2050)

    [found] = check_common_years(context)

    assert found.level is Level.ERROR and "no years in common" in found.message
    assert check_years_match(context) == []


def test_common_years_flags_a_file_with_no_years_in_range():
    components = two(second={"years": list(range(2200, 2301, 10))})

    [found] = check_common_years(ctx(*components))

    assert found.level is Level.ERROR
    assert "b.nc: no values" in found.message


def test_years_match_warns_when_years_differ():
    components = two(second={"years": YEARS[:-1]})

    [found] = check_years_match(ctx(*components))

    assert found.level is Level.WARNING
    assert "Years differ" in found.message and "14 years" in found.message


def test_years_match_accepts_years_that_match_after_subsetting():
    components = two(second={"years": list(range(2010, 2171, 10))})
    assert check_years_match(ctx(*components)) == []


def test_common_locations_flags_files_with_no_locations_in_common():
    components = two(first={"locations": (1,)}, second={"locations": (2,)})

    [found] = check_common_locations(ctx(*components))

    assert found.level is Level.ERROR and "no locations in common" in found.message


def test_locations_match_warns_when_locations_differ():
    components = two(first={"locations": (1, 2)}, second={"locations": (3, 1)})

    [found] = check_locations_match(ctx(*components))

    assert found.level is Level.WARNING and "Locations differ" in found.message


@pytest.mark.parametrize("coord", ["lat", "lon"])
def test_lat_lon_match_warns_when_local_files_differ(coord):
    coords = {"lat": [10.0], "lon": [5.0]}
    components = two(first=coords, second={**coords, coord: [coords[coord][0] + 1]})

    [found] = check_lat_lon_match(ctx(*components))

    assert found.level is Level.WARNING and f"'{coord}' differs" in found.message


def test_lat_lon_match_compares_only_common_locations():
    components = two(
        first={"locations": (1, 2), "lat": [10, 20], "lon": [5, 6]},
        second={"locations": (3, 1), "lat": [30, 10], "lon": [7, 5]},
    )
    assert check_lat_lon_match(ctx(*components)) == []


def test_lat_lon_match_ignores_global_files():
    components = two(
        first={"lat": [np.inf]}, second={"lat": [0.0]}, locations=(-1,), lon=[0.0]
    )
    assert check_lat_lon_match(ctx(*components)) == []


@pytest.mark.parametrize(
    "attr, value1, value2",
    [("scenario", "ssp245", "ssp585"), ("baseyear", 2005, 2000)],
)
def test_attrs_match_flags_different_values(attr, value1, value2):
    components = two(first={"attrs": {attr: value1}}, second={"attrs": {attr: value2}})

    [found] = check_attrs_match(ctx(*components))

    assert found.level is Level.ERROR
    assert f"different values of '{attr}'" in found.message


@pytest.mark.parametrize("scenario", ["NA", "N/A", "n/a", "na"])
def test_scenario_not_applicable_is_a_warning_not_a_mismatch(scenario):
    """Modules that don't depend on a scenario, such as vertical land motion,
    write 'NA'. They can be totaled with files that record one."""
    components = two(
        first={"attrs": ATTRS}, second={"attrs": {**ATTRS, "scenario": scenario}}
    )

    [found] = check_inputs(list(components), 2020, 2160, 10)

    assert found.rule == "attrs-recorded" and found.level is Level.WARNING
    assert "don't record 'scenario'" in found.message and found.paths == ("b.nc",)


def test_scenario_not_applicable_doesnt_hide_a_real_mismatch():
    components = [
        make_component(f"{s}.nc", attrs={"scenario": s})
        for s in ("ssp245", "NA", "ssp585")
    ]

    [found] = check_attrs_match(ctx(*components))

    assert found.level is Level.ERROR
    assert found.paths == ("ssp245.nc", "ssp585.nc")


def test_baseyear_na_is_still_a_mismatch():
    """Only 'scenario' can be not applicable."""
    components = two(
        first={"attrs": {"baseyear": 2005}}, second={"attrs": {"baseyear": "NA"}}
    )

    [found] = check_attrs_match(ctx(*components))

    assert found.level is Level.ERROR


def test_attrs_recorded_warns_for_each_missing_attr():
    components = two(first={"attrs": ATTRS})

    found = check_attrs_recorded(ctx(*components))

    assert [f.level for f in found] == [Level.WARNING, Level.WARNING]
    for attr, f in zip(("scenario", "baseyear"), found):
        assert f"don't record '{attr}'" in f.message and f.paths == ("b.nc",)
