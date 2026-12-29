import logging
from unittest.mock import patch

from click.testing import CliRunner

from facts_total.cli import main

from helpers import write_component_dataset

runner = CliRunner()


def cli_args(paths, output_path, pyear_end=2160):
    args = ["--name", "myname"]
    for path in paths:
        args += ["--item", str(path)]
    return args + [
        "--pyear-start",
        "2020",
        "--pyear-end",
        str(pyear_end),
        "--pyear-step",
        "10",
        "--output-path",
        str(output_path),
    ]


def test_cli_help_exits_zero():
    """--help runs and exits with 0"""
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0


@patch("facts_total.cli.total_and_write")
@patch("facts_total.cli.load_and_check", return_value=(["components"], []))
def test_cli_passes_arguments_to_service(mock_load_and_check, mock_total_and_write):
    result = runner.invoke(
        main, cli_args(["file1.nc", "file2.nc", "file3.nc"], "out.nc", 2150)
    )

    assert result.exit_code == 0, result.output
    mock_load_and_check.assert_called_once_with(
        paths=("file1.nc", "file2.nc", "file3.nc"),
        pyear_start=2020,
        pyear_end=2150,
        pyear_step=10,
    )
    mock_total_and_write.assert_called_once_with(
        ["components"],
        name="myname",
        pyear_start=2020,
        pyear_end=2150,
        output_path="out.nc",
    )


def test_cli_logs_warnings_and_writes_total(tmp_path, caplog):
    kwargs = dict(lat=[10.0], lon=[5.0])
    path1 = write_component_dataset(tmp_path / "file1.nc", units="mm", **kwargs)
    path2 = write_component_dataset(tmp_path / "file2.nc", units="m", **kwargs)
    outpath = tmp_path / "total.nc"

    with caplog.at_level(logging.WARNING):
        result = runner.invoke(main, cli_args([path1, path2], outpath))

    assert result.exit_code == 0, result.output
    assert outpath.exists()
    assert any("units 'm'" in r.getMessage() for r in caplog.records)


def test_cli_exits_with_every_error_and_writes_nothing(tmp_path):
    path1 = write_component_dataset(
        tmp_path / "five.nc", n_samples=5, attrs={"scenario": "ssp245"}
    )
    path2 = write_component_dataset(
        tmp_path / "three.nc", n_samples=3, attrs={"scenario": "ssp585"}
    )
    outpath = tmp_path / "total.nc"

    result = runner.invoke(main, cli_args([path1, path2], outpath))

    assert result.exit_code == 1
    assert "2 error(s)" in result.output
    assert "'samples' differs" in result.output
    assert "different values of 'scenario'" in result.output
    assert not outpath.exists()
