import numpy as np
import xarray as xr
from facts_total.service import (
    item_tuple_to_list,
    run_facts_total,
)
from hypothesis import given, strategies as st

from test_core import YEARS, write_component_dataset

tuples_of_str = st.lists(
    st.text(alphabet=st.characters(whitelist_categories=("L", "N")), min_size=1),
    min_size=0,
    max_size=20,
).map(tuple)


@given(items=tuples_of_str)
def test_item_tuple_to_list_returns_list(items):
    """items arg from cli is a tuple of str. test that service fn correctly turns into list."""
    result = item_tuple_to_list(items)
    assert isinstance(result, list)
    assert result == list(items)


def test_run_facts_total_writes_total_of_input_files(tmp_path):
    """End to end: read two component files, total them and write the result."""
    kwargs = {"locations": (1, 2), "lat": [10.0, 20.0], "lon": [5.0, 6.0]}
    path1 = write_component_dataset(tmp_path / "file1.nc", YEARS, value=1.0, **kwargs)
    path2 = write_component_dataset(tmp_path / "file2.nc", YEARS, value=2.5, **kwargs)
    outpath = tmp_path / "total.nc"

    run_facts_total(
        name="my_workflow",
        item=(str(path1), str(path2)),
        output_path=str(outpath),
        pyear_start=2020,
        pyear_end=2160,
        pyear_step=10,
    )

    with xr.open_dataset(outpath) as total:
        slc = total["sea_level_change"]
        assert slc.dims == ("samples", "years", "locations")
        np.testing.assert_array_equal(slc.values, 3.5)
        assert total["years"].values.tolist() == YEARS
        np.testing.assert_array_equal(total["lat"].values, [10.0, 20.0])
        np.testing.assert_array_equal(total["lon"].values, [5.0, 6.0])
        assert slc.attrs["units"] == "mm"
        assert slc.attrs["workflow_name"] == "my_workflow"
        assert str(path1) in total.attrs["source"]
        assert str(path2) in total.attrs["source"]
