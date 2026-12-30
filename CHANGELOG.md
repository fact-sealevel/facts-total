# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] 

### Added
- Reads the new output layouts, so modules can move to them one at a time. ([PR #33](https://github.com/fact-sealevel/facts-total/pull/33), [@e-marshall](https://github.com/e-marshall)) The new layouts are:
  - new GMSL: `sea_level_change` with dimensions `sample`, `year`, `budget_term` and `source_region`, and no `lat`, `lon` or location. Each file is summed over its budget term and source regions;
  - new RSL: `sample`, `year`, `location`, with `lat` and `lon`.
- New and legacy files of the same kind (GMSL or RSL) can be totaled together. Inside facts-total, GMSL data carries no location information: a legacy GMSL file's placeholder location (`-1` or `inf`), `lat` and `lon` are dropped when it is read. A GMSL total is still written in the legacy layout, with `locations = -1` and `lat` and `lon` set to `inf`, whatever the inputs carry. (Issue [#23](https://github.com/fact-sealevel/facts-total/issues/23), [PR #33](https://github.com/fact-sealevel/facts-total/pull/33), [@e-marshall](https://github.com/e-marshall))

### Fixed
- Files with different `samples`, `years` (after subsetting to `--pyear-start`/`--pyear-end`) or `locations` were combined by filling the gaps with NaN, and the sum skipped NaN, so the total was wrong without an error. For example, totaling a 5-sample file and a 3-sample file of ones gave `[2, 2, 2, 1, 1]`. Files with different `samples` now stop the run with an error. When `years` or `locations` differ, only the years and locations every file has are totaled, with a warning listing each file's values. (Issue [#26](https://github.com/fact-sealevel/facts-total/issues/26), [PR #27](https://github.com/fact-sealevel/facts-total/pull/27), [PR #30](https://github.com/fact-sealevel/facts-total/pull/30), [@e-marshall](https://github.com/e-marshall))

### Changed
- facts-total now stops with an error where a total would be invalid or impossible, so some runs that used to finish with a wrong total now stop. The command reports every error at once, naming the files involved, exits with code 1 without a traceback, and writes nothing. (Issue [#25](https://github.com/fact-sealevel/facts-total/issues/25), [PR #27](https://github.com/fact-sealevel/facts-total/pull/27), [PR #30](https://github.com/fact-sealevel/facts-total/pull/30), [PR #31](https://github.com/fact-sealevel/facts-total/pull/31), [PR #32](https://github.com/fact-sealevel/facts-total/pull/32), [PR #33](https://github.com/fact-sealevel/facts-total/pull/33), [@e-marshall](https://github.com/e-marshall)) It stops when:
  - `samples` differ between files;
  - GMSL (global) and RSL (local) files are totaled together. A legacy GMSL file is one whose only location is `-1` or `inf`;
  - files record different `scenario` or `baseyear` global attributes. A `scenario` of `NA` or `N/A` (in any case) counts as not recorded, because some modules, such as vertical land motion, don't depend on one;
  - a file has no years between `--pyear-start` and `--pyear-end`, or the files have no years or locations in common;
  - `sea_level_change` isn't in one of the accepted layouts (legacy GMSL or RSL, new GMSL, new RSL). Only these errors are reported when a file's layout isn't accepted.
- Differences that don't make a total invalid are logged as warnings. (Issue [#25](https://github.com/fact-sealevel/facts-total/issues/25), [PR #27](https://github.com/fact-sealevel/facts-total/pull/27), [PR #30](https://github.com/fact-sealevel/facts-total/pull/30), [PR #31](https://github.com/fact-sealevel/facts-total/pull/31), [@e-marshall](https://github.com/e-marshall)) facts-total warns and carries on when:
  - `years` differ between files (only the common years are totaled), including when year steps differ between files;
  - a file's year step differs from `--pyear-step`;
  - `locations` differ between files (only the common locations are totaled);
  - local files have different `lat` or `lon` (the first file's are used);
  - `sea_level_change` declares `units` other than `mm`;
  - a file doesn't record `scenario` or `baseyear`.
- Input checks are in a new module, `checks.py`. Each check is a rule that returns findings and doesn't raise or log, and a policy table (`POLICY`) decides which rules are errors and which are warnings. `check_inputs` returns every finding, and the CLI logs the warnings and stops if there are errors. ([PR #31](https://github.com/fact-sealevel/facts-total/pull/31), [PR #32](https://github.com/fact-sealevel/facts-total/pull/32), [@e-marshall](https://github.com/e-marshall))
- `read_component` moved to `io.py` and only reads a file. `core.get_projections` is replaced by `select_common_coords`, which subsets the files to the pyear range and to the years and locations they share, and `combine_components`. ([PR #30](https://github.com/fact-sealevel/facts-total/pull/30), [PR #31](https://github.com/fact-sealevel/facts-total/pull/31), [PR #32](https://github.com/fact-sealevel/facts-total/pull/32), [@e-marshall](https://github.com/e-marshall))
- `service.run_facts_total` is replaced by two steps: `load_and_check`, which reads the files and returns them with the findings, and `total_and_write`. Python callers that used `run_facts_total` or `get_projections` need to call these instead, and decide what to do with the findings. ([PR #32](https://github.com/fact-sealevel/facts-total/pull/32), [@e-marshall](https://github.com/e-marshall))
- Internally, dimensions are named `sample`, `year` and `location`. Input files with the legacy names `samples`, `years` and `locations` are renamed on reading, and output is renamed back just before writing, so output files are unchanged. Error messages use the singular names. (Issue [#22](https://github.com/fact-sealevel/facts-total/issues/22), [PR #29](https://github.com/fact-sealevel/facts-total/pull/29), [@e-marshall](https://github.com/e-marshall))
- The output's global attributes are set by facts-total instead of being copied from the first input file, so a total no longer carries one input's `title`, `description` or `comment`. `Conventions` isn't written at all, because the output hasn't been checked against a CF version. ([PR #34](https://github.com/fact-sealevel/facts-total/pull/34), [@e-marshall](https://github.com/e-marshall)) The attributes written are:
  - `title`: `Total global mean sea-level change from N component files`, or `Total relative sea-level change from N component files`;
  - `source`: the input files, as before;
  - `history`: a new entry (time, facts-total version, number of files and workflow name), followed by every line of each input's `history`, prefixed with the input's path. It also notes each input that doesn't record a `history`, `scenario` or `baseyear`;
  - `scenario` and `baseyear`, when any input records them.
- Files are read one at a time and combined with `join="exact"` instead of with `open_mfdataset(join="outer")`. The `year_step` dimension is no longer added to the combined dataset. ([PR #27](https://github.com/fact-sealevel/facts-total/pull/27), [@e-marshall](https://github.com/e-marshall))
- Tests: removed overlapping tests, checked totals against known values instead of against the code under test, and added an end-to-end test of reading, totaling and writing, which had none. The I/O tests no longer depend on `core.py`. ([PR #27](https://github.com/fact-sealevel/facts-total/pull/27), [@e-marshall](https://github.com/e-marshall))

## [0.2.1] 

### Fixed
- Fixed dim order checking + general refactor ([PR #20](https://github.com/fact-sealevel/facts-total/pull/20), [@e-marshall](https://github.com/e-marshall))

### Added
- Tests added ([PR #21](https://github.com/fact-sealevel/facts-total/pull/21),[@e-marshall](https://github.com/e-marshall))

## [0.2.0] - 2026-08-20

### Fixed
- Added a function to re-order dimensions to a fixed, canonical order before totaling ([PR #19](https://github.com/fact-sealevel/facts-total/pull/19),[@e-marshall](https://github.com/e-marshall))

## [0.1.4] - 2026-07-01

### Changed
- Added multi-arch container build in CI ([PR #18](https://github.com/fact-sealevel/facts-total/pull/18), [@e-marshall](https://github.com/e-marshall))


## [0.1.3] - 2026-02-25

### Changed
- Temporary fix: removed lines in `format_projections()` that check that lat/lons of cubes to be combined are equal. ([PR 16](https://github.com/fact-sealevel/facts-total/pull/16), [@e-marshall](https://github.com/e-marshall))


## [0.1.2] - 2025-12-19

### Changed
- Updated 'source' attribute to include full path of files passed to totaling step (Issue [#13](https://github.com/fact-sealevel/facts-total/issues/13), PR [#14](https://github.com/fact-sealevel/facts-total/pull/14), [@e-marshall](https://github.com/e-marshall))


## [0.1.1] - 2025-12-18

### Fixed
- Fixed attrs dropped from totaled cube (Issue [#11](https://github.com/fact-sealevel/facts-total/issues/11), PR [12](https://github.com/fact-sealevel/facts-total/pull/12), [@e-marshall](https://github.com/e-marshall))

## [0.1.0] - 2025-12-16

- Initial release

[Unreleased]: https://github.com/fact-sealevel/facts-total/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/fact-sealevel/facts-total/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/fact-sealevel/facts-total/compare/v0.1.4...v0.2.0
[0.1.4]: https://github.com/fact-sealevel/facts-total/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/fact-sealevel/facts-total/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/fact-sealevel/facts-total/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/fact-sealevel/facts-total/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/fact-sealevel/facts-total/releases/tag/v0.1.0
