import re
from importlib.metadata import PackageNotFoundError

import pytest
import numpy as np
import xarray as xr

from facts_total.core import (
    GMSL_DIMS,
    RSL_DIMS,
    LEGACY_TO_INTERNAL_NAMES,
    combine_components,
    format_projections,
    normalize_slc_dim_order,
    input_layout,
    output_attrs,
    select_common_coords,
    to_internal_layout,
    to_internal_names,
    to_legacy_layout,
    total_projections,
)

from facts_total.io import ComponentFile
from facts_total.service import load_and_check, total_and_write

from helpers import (
    LAYOUTS,
    YEARS,
    make_component,
    make_component_dataset,
    make_new_gmsl_dataset,
    write_component_dataset,
    write_layout,
    write_new_gmsl_dataset,
)


def select(components, pyear_start=2020, pyear_end=2160):
    return select_common_coords(list(components), pyear_start, pyear_end)


def total(components, pyear_start=2020, pyear_end=2160):
    """Selects, combines, formats and totals in-memory components."""
    combined = combine_components(select(components, pyear_start, pyear_end))
    return total_projections(format_projections(combined), "wf")


def make_dataset(dim_order):
    """Helper function to create minimal dataset"""

    sizes = {"sample": 100, "year": 15, "location": 1}
    shape = [sizes[d] for d in dim_order]
    return xr.Dataset(
        {"sea_level_change": xr.DataArray(np.ones(shape), dims=dim_order)},
        coords={
            "sample": np.arange(100),
            "year": np.arange(2020, 2161, 10),
            "location": np.array([12]),
        },
    )


def make_projections_dataset(dim_order, n_files=2):
    """Helper function to create a minimal dataset resembling the combined
    output of get_projections, suitable as input to format_projections"""

    sizes = {"sample": 100, "year": 15, "location": 1, "file": n_files}
    shape = [sizes[d] for d in dim_order]
    # Every file has the same lat/lon, as real inputs must (get_projections
    # checks this for local files).
    lat_values = np.tile(np.arange(sizes["location"], dtype=float), (n_files, 1))
    lon_values = lat_values + 100
    return xr.Dataset(
        {
            "sea_level_change": xr.DataArray(np.ones(shape), dims=dim_order),
            "lat": xr.DataArray(lat_values, dims=("file", "location")),
            "lon": xr.DataArray(lon_values, dims=("file", "location")),
        },
        coords={
            "sample": np.arange(sizes["sample"]),
            "year": np.arange(2020, 2161, 10),
            "location": np.array([12]),
            "file": [f"file{i}.nc" for i in range(n_files)],
        },
    )


def test_normalize_dim_order_nonstandard():
    ds = make_dataset(("year", "location", "sample"))
    # Copy before the call: normalize_slc_dim_order changes ds in place.
    expected = ds["sea_level_change"].transpose("sample", "year", "location").copy()

    result = normalize_slc_dim_order(ds)

    assert result["sea_level_change"].dims == ("sample", "year", "location")
    np.testing.assert_array_equal(result["sea_level_change"].values, expected.values)


def test_normalize_dim_order_already_canonical():
    ds = make_dataset(("sample", "year", "location"))
    result = normalize_slc_dim_order(ds)
    assert result["sea_level_change"].dims == ("sample", "year", "location")


def test_to_internal_names_renames_legacy_dimensions():
    ds = make_dataset(("sample", "year", "location")).rename(
        {v: k for k, v in LEGACY_TO_INTERNAL_NAMES.items()}
    )

    result = to_internal_names(ds)

    assert result["sea_level_change"].dims == RSL_DIMS
    assert set(result.coords) == set(RSL_DIMS)


def test_to_internal_names_leaves_internal_names_unchanged():
    ds = make_dataset(("sample", "year", "location"))

    result = to_internal_names(ds)

    assert result["sea_level_change"].dims == RSL_DIMS


def test_to_legacy_layout_renames_to_legacy_dimensions():
    ds = make_dataset(("sample", "year", "location"))

    result = to_legacy_layout(ds)

    assert result["sea_level_change"].dims == ("samples", "years", "locations")
    assert set(result.coords) == {"samples", "years", "locations"}


def test_format_projections_returns_ds_with_correct_dim_order():
    ds = make_projections_dataset(("file", "year", "sample", "location"))
    result = format_projections(ds)
    dims = tuple(d for d in result["sea_level_change"].dims if d in RSL_DIMS)
    assert dims == RSL_DIMS


def test_format_projections_detaches_lat_lon_from_file_dim():
    ds = make_projections_dataset(("file", "year", "sample", "location"))
    result = format_projections(ds)
    assert result["lat"].dims == ("location",)
    assert result["lon"].dims == ("location",)
    np.testing.assert_array_equal(result["lat"].values, ds["lat"].isel(file=0).values)
    np.testing.assert_array_equal(result["lon"].values, ds["lon"].isel(file=0).values)


def test_format_projections_casts_lat_lon_to_float32():
    ds = make_projections_dataset(("file", "year", "sample", "location"))
    result = format_projections(ds)
    assert result["lat"].dtype == np.float32
    assert result["lon"].dtype == np.float32


def test_total_projections_sums_over_file_dim():
    ds = make_projections_dataset(("file", "year", "sample", "location"))
    formatted = format_projections(ds)
    result = total_projections(formatted, workflow_name="test_workflow")

    assert "file" not in result.dims
    # Two files of ones.
    np.testing.assert_array_equal(result["sea_level_change"].values, 2.0)


def test_total_projections_sets_sea_level_change_attrs():
    ds = make_projections_dataset(("file", "year", "sample", "location"))
    formatted = format_projections(ds)
    result = total_projections(formatted, workflow_name="my_workflow")

    attrs = result["sea_level_change"].attrs
    assert attrs["units"] == "mm"
    assert attrs["workflow_name"] == "my_workflow"
    assert np.isnan(attrs["missing_value"])


# --- Selecting and combining ------------------------------------------------


def test_combine_components_combines_along_file_dim():
    result = combine_components(
        [make_component("file1.nc"), make_component("file2.nc")]
    )

    assert result.sizes["file"] == 2
    assert result["file"].values.tolist() == ["file1.nc", "file2.nc"]


def test_select_subsets_to_pyear_range():
    [component] = select([make_component(years=list(range(2010, 2171, 10)))])
    assert component.ds["year"].values.tolist() == YEARS


def test_select_keeps_uneven_years_in_range():
    [component] = select([make_component(years=[2020, 2030, 2050])], pyear_end=2050)
    assert component.ds["year"].values.tolist() == [2020, 2030, 2050]


def test_select_normalizes_dim_order():
    [component] = select([make_component(dim_order=("locations", "years", "samples"))])
    assert component.ds["sea_level_change"].dims == RSL_DIMS


def test_select_keeps_common_years_when_year_steps_differ():
    components = [
        make_component("a.nc"),
        make_component("b.nc", years=list(range(2020, 2161, 5))),
    ]

    for component in select(components):
        assert component.ds["year"].values.tolist() == YEARS


# --- Totals -------------------------------------------------------------------


def test_total_of_matching_files_is_correct():
    kwargs = dict(locations=(1, 2), lat=[10.0, 20.0], lon=[5.0, 6.0])
    components = [
        make_component("a.nc", value=1.0, **kwargs),
        make_component("b.nc", value=2.5, **kwargs),
    ]

    result = total(components)

    assert result["sea_level_change"].dims == RSL_DIMS
    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)
    np.testing.assert_array_equal(result["lat"].values, [10.0, 20.0])


def test_total_covers_only_common_years():
    kwargs = dict(lat=[10.0], lon=[5.0])
    components = [
        make_component("a.nc", **kwargs),
        make_component("b.nc", years=YEARS[:-1], **kwargs),
    ]

    result = total(components)

    assert result["year"].values.tolist() == YEARS[:-1]
    np.testing.assert_array_equal(result["sea_level_change"].values, 2.0)


def test_total_covers_only_common_locations():
    components = [
        make_component("a.nc", locations=(1, 2), lat=[10, 20], lon=[5, 6]),
        make_component("b.nc", locations=(3, 1), lat=[30, 10], lon=[7, 5]),
    ]

    result = total(components)

    assert result["location"].values.tolist() == [1]
    np.testing.assert_array_equal(result["lat"].values, [10.0])
    np.testing.assert_array_equal(result["sea_level_change"].values, 2.0)


def test_total_uses_first_files_lat_lon_when_they_differ():
    components = [
        make_component("a.nc", lat=[10.0], lon=[5.0]),
        make_component("b.nc", lat=[11.0], lon=[6.0]),
    ]

    result = total(components)

    np.testing.assert_array_equal(result["lat"].values, [10.0])
    np.testing.assert_array_equal(result["lon"].values, [5.0])


def test_global_files_using_minus_one_and_inf_total_together():
    kwargs = dict(lat=[np.inf], lon=[np.inf])
    components = [
        make_component("a.nc", locations=(-1,), value=1.0, **kwargs),
        make_component("b.nc", locations=(np.inf,), value=2.5, **kwargs),
    ]

    result = to_legacy_layout(total(components))

    assert result["locations"].values.tolist() == [-1]
    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)


def test_global_files_with_different_lat_are_combined():
    kwargs = dict(locations=(-1,), lon=[0.0])
    components = [
        make_component("a.nc", lat=[np.inf], **kwargs),
        make_component("b.nc", lat=[0.0], **kwargs),
    ]

    assert combine_components(select(components)).sizes["file"] == 2


# --- New layouts ---------------------------------------------------------------


def total_files(paths, tmp_path):
    """Runs the service on files and returns the written total."""
    outpath = tmp_path / "total.nc"
    components, findings = load_and_check(
        [str(p) for p in paths], pyear_start=2020, pyear_end=2160, pyear_step=10
    )
    assert not [f for f in findings if f.level.value == "error"], findings
    total_and_write(
        components,
        name="wf",
        pyear_start=2020,
        pyear_end=2160,
        output_path=str(outpath),
    )
    with xr.open_dataset(outpath) as ds:
        return ds.load()


@pytest.mark.parametrize("reverse_dims", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_each_layout_gives_expected_total_in_any_dim_order(
    tmp_path, layout, reverse_dims
):
    """Spec I1, O5: every accepted layout is read, whatever its dimension order."""
    path1 = write_layout(tmp_path / "file1.nc", layout, 1.0, reverse_dims)
    path2 = write_layout(tmp_path / "file2.nc", layout, 2.5, reverse_dims)

    result = total_files([path1, path2], tmp_path)

    assert result["sea_level_change"].dims == ("samples", "years", "locations")
    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)


def test_new_gmsl_files_without_lat_lon_or_location_are_totaled(tmp_path):
    """Spec I1: new GMSL files need no lat, lon or location dimension."""
    path1 = write_new_gmsl_dataset(
        tmp_path / "glaciers.nc", regions={"rgi01": 1.0, "rgi02": 2.0}
    )
    path2 = write_new_gmsl_dataset(
        tmp_path / "lws.nc", regions={"global": 0.5}, budget_term="landwaterstorage"
    )

    result = total_files([path1, path2], tmp_path)

    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)
    assert result["locations"].values.tolist() == [-1]


@pytest.mark.parametrize(
    "layout, expected",
    [
        ("new_gmsl", "new_gmsl"),
        ("legacy_gmsl", "legacy_gmsl"),
        ("new_rsl", "rsl"),
        ("legacy_rsl", "rsl"),
    ],
)
def test_input_layout_names_each_layout(tmp_path, layout, expected):
    path = write_layout(tmp_path / "file.nc", layout, 1.0)

    with xr.open_dataset(path) as ds:
        assert input_layout(to_internal_names(ds)) == expected


def test_input_layout_treats_inf_location_as_legacy_gmsl():
    ds = make_component_dataset(locations=(np.inf,))
    assert input_layout(to_internal_names(ds)) == "legacy_gmsl"


@pytest.mark.parametrize("layout", ["new_gmsl", "legacy_gmsl"])
def test_to_internal_layout_gives_gmsl_no_location_information(tmp_path, layout):
    """Spec I1, I6: GMSL files have no location, lat or lon after reading."""
    path = write_layout(tmp_path / "file.nc", layout, 1.0)

    with xr.open_dataset(path) as ds:
        result = to_internal_layout(ComponentFile(str(path), to_internal_names(ds)))

    assert result.ds["sea_level_change"].dims == GMSL_DIMS
    assert "location" not in result.ds.dims
    assert "lat" not in result.ds and "lon" not in result.ds
    assert result.ds["sea_level_change"].dtype == np.float64


def test_to_internal_layout_records_budget_term_pairs():
    ds = make_new_gmsl_dataset(regions={"rgi01": 1.0, "rgi02": 2.0})

    result = to_internal_layout(ComponentFile("file.nc", ds))

    assert result.budget_terms == (("glaciers", "rgi01"), ("glaciers", "rgi02"))


def test_to_internal_layout_keeps_units_after_summing():
    """Spec I7: summing over source regions keeps the units attribute, so the
    units check still sees it."""
    ds = make_new_gmsl_dataset(regions={"a": 1.0, "b": 2.0}, units="m")

    result = to_internal_layout(ComponentFile("file.nc", ds))

    assert result.ds["sea_level_change"].attrs["units"] == "m"


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_gmsl_total_placeholders_dont_depend_on_inputs_or_order(tmp_path, order):
    """Spec O3, O8: a GMSL total gets locations = [-1] and inf lat/lon, whatever
    the inputs carry and whatever their order."""
    paths = [
        write_component_dataset(
            tmp_path / "legacy.nc", locations=(-1,), lat=[0.0], lon=[0.0]
        ),
        write_new_gmsl_dataset(tmp_path / "new.nc"),
    ]

    result = total_files([paths[i] for i in order], tmp_path)

    assert result["sea_level_change"].dims == ("samples", "years", "locations")
    assert result["locations"].values.tolist() == [-1]
    assert np.isinf(result["lat"].values).all()
    assert np.isinf(result["lon"].values).all()


def test_new_and_legacy_gmsl_with_same_data_give_equal_totals(tmp_path):
    """Spec O5: a file's layout doesn't change the total."""
    data = np.random.default_rng(0).normal(size=(100, len(YEARS)))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    new = write_new_gmsl_dataset(tmp_path / "a" / "f.nc", regions={"global": data})
    legacy = write_component_dataset(
        tmp_path / "b" / "f.nc",
        dim_order=("samples", "years", "locations"),
        value=data[:, :, None],
        locations=(-1,),
        lat=[np.inf],
        lon=[np.inf],
    )

    new_total = total_files([new], tmp_path / "a")
    legacy_total = total_files([legacy], tmp_path / "b")

    np.testing.assert_allclose(
        new_total["sea_level_change"].values, legacy_total["sea_level_change"].values
    )


def test_several_source_regions_equal_sum_of_single_region_files(tmp_path):
    """Spec O5: a new GMSL file is summed over its source regions."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 100, len(YEARS)))
    both = to_internal_layout(
        ComponentFile(
            "both.nc", make_new_gmsl_dataset(regions={"rgi01": a, "rgi02": b})
        )
    )
    one = to_internal_layout(
        ComponentFile("one.nc", make_new_gmsl_dataset(regions={"rgi01": a}))
    )
    two = to_internal_layout(
        ComponentFile("two.nc", make_new_gmsl_dataset(regions={"rgi02": b}))
    )

    np.testing.assert_allclose(
        total([both])["sea_level_change"].values,
        total([one, two])["sea_level_change"].values,
    )


@pytest.mark.parametrize("kind", ["gmsl", "rsl"])
def test_new_and_legacy_layouts_total_together(tmp_path, kind):
    """Spec I1: new and legacy files of the same kind can be totaled together."""
    path1 = write_layout(tmp_path / "new.nc", f"new_{kind}", 1.0)
    path2 = write_layout(tmp_path / "legacy.nc", f"legacy_{kind}", 2.5)

    result = total_files([path1, path2], tmp_path)

    np.testing.assert_array_equal(result["sea_level_change"].values, 3.5)


# --- Output attributes ------------------------------------------------------

HISTORY_FIRST_LINE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: facts-total \S+ totaled 2 files "
    r"\(workflow \S+\)$"
)

FIRST_FILE_ATTRS = {
    "title": "Global mean sea-level contribution from EAIS",
    "Conventions": "CF-1.11",
    "description": "Global SLR contribution from Thermal Expansion",
    "comment": "Included Models: ...",
    "history": "2026-10-23T13:34:44Z: created by FACTS2 pipeline None",
    "scenario": "ssp245",
    "baseyear": 2005,
}


def test_output_attrs_are_only_the_ones_facts_total_sets():
    """Nothing is inherited from the first input, and there's no
    'Conventions'."""
    components = [
        make_component("a.nc", attrs=FIRST_FILE_ATTRS),
        make_component("b.nc", attrs={"scenario": "ssp245", "baseyear": 2005}),
    ]

    attrs = output_attrs(components, "wf")

    assert set(attrs) == {"title", "source", "history", "scenario", "baseyear"}


def test_output_attrs_source_lists_inputs_in_order():
    """'source' names the input files, in input order."""
    components = [make_component("file0.nc"), make_component("file1.nc")]

    attrs = output_attrs(components, "wf")

    assert attrs["source"] == (
        "FACTS2: Post-processing total among available contributors: file0.nc,file1.nc"
    )


@pytest.mark.parametrize(
    "locations, kind",
    [((-1,), "global mean"), ((1, 2), "relative")],
)
def test_output_attrs_title_names_kind_and_number_of_files(locations, kind):
    """The title says whether it's a GMSL or RSL total, and of how
    many files."""
    components = [make_component(f"{i}.nc", locations=locations) for i in range(3)]

    attrs = output_attrs(components, "wf")

    assert attrs["title"] == f"Total {kind} sea-level change from 3 component files"


def test_output_attrs_takes_scenario_and_baseyear_from_any_input():
    """Carried over even when only the second file records them."""
    components = [
        make_component("a.nc"),
        make_component("b.nc", attrs={"scenario": "ssp585", "baseyear": 2005}),
    ]

    attrs = output_attrs(components, "wf")

    assert attrs["scenario"] == "ssp585"
    assert attrs["baseyear"] == 2005


def test_output_attrs_leave_out_scenario_and_baseyear_when_no_input_has_them():
    attrs = output_attrs([make_component("a.nc"), make_component("b.nc")], "wf")

    assert "scenario" not in attrs and "baseyear" not in attrs


def test_output_attrs_dont_depend_on_input_order_except_source_and_history():
    """Reordering the inputs changes only 'source' and 'history'."""
    a = make_component("a.nc", attrs={"title": "A", "scenario": "ssp245"})
    b = make_component("b.nc", attrs={"title": "B", "baseyear": 2005})

    forward = output_attrs([a, b], "wf")
    backward = output_attrs([b, a], "wf")

    for name in ("title", "scenario", "baseyear"):
        assert forward[name] == backward[name]


@pytest.mark.parametrize("na_first", [True, False])
def test_output_attrs_ignore_a_scenario_of_na(na_first):
    """The total gets the real scenario, whichever file comes first, and its
    history says which file had none."""
    components = [
        make_component("vlm.nc", attrs={"scenario": "NA", "baseyear": 2005}),
        make_component("lws.nc", attrs={"scenario": "ssp245", "baseyear": 2005}),
    ]

    attrs = output_attrs(components if na_first else components[::-1], "wf")

    assert attrs["scenario"] == "ssp245"
    assert "[vlm.nc] (no scenario recorded)" in attrs["history"].splitlines()


def test_output_attrs_leave_out_scenario_when_every_input_has_na():
    components = [make_component(p, attrs={"scenario": "NA"}) for p in ("a", "b")]

    assert "scenario" not in output_attrs(components, "wf")


def test_output_history_starts_with_a_facts_total_entry():
    """The new entry comes first, with the time, version, number of
    files and workflow name."""
    components = [make_component("a.nc"), make_component("b.nc")]

    first, *_ = output_attrs(components, "my_wf")["history"].splitlines()

    assert HISTORY_FIRST_LINE.match(first)
    assert first.endswith("(workflow my_wf)")


def test_output_history_records_the_installed_version(monkeypatch):
    monkeypatch.setattr("facts_total.core.version", lambda name: "9.8.7")

    history = output_attrs([make_component()], "wf")["history"]

    assert ": facts-total 9.8.7 totaled" in history


def test_output_history_says_unknown_version_when_not_installed(monkeypatch):
    def not_installed(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("facts_total.core.version", not_installed)

    history = output_attrs([make_component()], "wf")["history"]

    assert ": facts-total unknown totaled" in history


def test_output_history_appends_each_inputs_history_with_its_path():
    """Every line of each input's history follows, prefixed with the
    input's path, in input order. An input with no history still appears."""
    shared = {"scenario": "ssp245", "baseyear": 2005}
    components = [
        make_component("a.nc", attrs={**shared, "history": "step 1\nstep 2"}),
        make_component("b.nc", attrs=shared),
        make_component("c.nc", attrs={**shared, "history": "created"}),
    ]

    _, *rest = output_attrs(components, "wf")["history"].splitlines()

    assert rest == [
        "[a.nc] step 1",
        "[a.nc] step 2",
        "[b.nc] (no history recorded)",
        "[c.nc] created",
    ]


def test_output_history_notes_inputs_missing_scenario_or_baseyear():
    """The total carries a.nc's scenario, so its history says which inputs
    didn't record one."""
    components = [
        make_component("a.nc", attrs={"history": "made", "scenario": "ssp245"}),
        make_component("b.nc", attrs={"history": "made", "baseyear": 2005}),
        make_component("c.nc", attrs={"history": "made"}),
    ]

    _, *rest = output_attrs(components, "wf")["history"].splitlines()

    assert rest == [
        "[a.nc] made",
        "[a.nc] (no baseyear recorded)",
        "[b.nc] made",
        "[b.nc] (no scenario recorded)",
        "[c.nc] made",
        "[c.nc] (no scenario recorded)",
        "[c.nc] (no baseyear recorded)",
    ]


def test_output_history_keeps_a_new_gmsl_files_history():
    """Converting a new-layout GMSL file keeps its history."""
    component = to_internal_layout(
        ComponentFile("gmsl.nc", make_new_gmsl_dataset(attrs={"history": "made"}))
    )

    _, *rest = output_attrs([component], "wf")["history"].splitlines()

    assert rest[0] == "[gmsl.nc] made"
