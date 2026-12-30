# facts-total

This is a minimal prototype of a total module for summing sealevel rise projections generated from different sources and modules. `facts-total` is a CLI tool that accepts a path to each netCDF file you would like summed as well as an output path where the summed result will be written. Each input netCDF file represents output from a FACTS sea level component module. It is the responsibility of the user to ensure that the desired and correct files are specified.

`facts-total` totals either global mean sea-level (GMSL) files or relative sea-level (RSL) files, in these layouts of `sea_level_change`:

| Layout | Dimensions |
|---|---|
| New GMSL | `sample, year, budget_term, source_region`, with no `lat`, `lon` or location |
| Legacy GMSL | `samples, years, locations`, with a single location of `-1` (or `inf`) |
| New RSL | `sample, year, location`, with `lat` and `lon` |
| Legacy RSL | `samples, years, locations`, with `lat` and `lon` |

Dimension order doesn't matter, and new and legacy files of the same kind (GMSL or RSL) can be totaled together. The total is written in the legacy layout; a GMSL total has `locations = -1`, and `lat` and `lon` set to `inf`.

`facts-total` stops with an error only when a total would be invalid: if a file isn't in one of these layouts; if the files mix GMSL and RSL files; if their `samples` differ; or if they record different `scenario` or `baseyear` attributes. It reports every error at once, listing the files involved, exits with code 1 and writes nothing.

Other differences are the user's responsibility, and `facts-total` logs a warning and but does not stop the execution. Sea-level components can be run with different values for common parameters such as `pyear-start`, `pyear-end` and `pyear-step`. `facts-total` subsets each file to the `--pyear-start` to `--pyear-end` range specified by the CLI arguments passed ot the module. If the years still differ between files, for example because a file ends before `--pyear-end` or uses a different year step, only the years every file has are totaled. Likewise, if local files have different `locations`, only the locations every file has are totaled, and if their `lat` or `lon` differ, the first file's are used. It also warns if `sea_level_change` has units other than `mm`. If there are no years or locations in common, it stops with an error.

## Example usage 

Run `facts-total` in a container. Mount the directory containing the input data as a volume, and the directory where you'd like to write the output file. Then, use the file names in the actual arguments. Pass the desired `pyear-start`, `pyear-end`, and `pyear-step`:
```shell
docker run --rm \
-v /path/to/input/data:/mnt/total_in \
-v /path/to/output/data:/mnt/total_out \
ghcr.io/fact-sealevel/facts-total:0.1.4 \
--item /mnt/total_in/module_output_1.nc \
--item /mnt/total_in/module_output_2.nc \
--item /mnt/total_in/module_output_3.nc \
--pyear-start 2020 \
--pyear-end 2150 \
--pyear-step 10 \
--output-path /mnt/total_out/totaled_output.nc
```

## Features 
```shell
Usage: facts-total [OPTIONS]

Options:
  --name TEXT            Name of the workflow being totaled.  [default:
                         my_workflow_name]
  --item TEXT            Paths to component-level projection netcdf files to
                         be totaled.  [required]
  --pyear-start INTEGER  Enter the pyear-start value used for the individual
                         modules. If modules used different pyear-start
                         values, enter the one you would like used for the
                         totaled output.  [required]
  --pyear-end INTEGER    Enter the pyear-end value used for the individual
                         modules. If modules used different pyear-end values,
                         enter the one you would like used for the totaled
                         output.  [required]
  --pyear-step INTEGER   Enter the pyear-step value used for the individual
                         modules. If modules used different pyear-step values,
                         enter the one you would like used for the totaled
                         output.  [required]
  --output-path TEXT     Path to write totaled projections netcdf file.
                         [required]
  --help                 Show this message and exit.
```

See the above by running:
```shell
docker run --rm facts-total --help
```

## Results

If this module runs successfully, it will write a NetCDF file to the provided location. The file contains the summmed projections from the provided inputs. 

## Build the container locally
You can build the container with Docker by cloning the repository locally and then running the following command from the repository root:

```shell
docker build -t facts-total .
```
## Support 

Source code is available online at https://github.com/fact-sealevel/facts-total. This software is open source, available under the MIT license.

Please file issues in the issue tracker at https://github.com/fact-sealevel/facts-total/issues.
