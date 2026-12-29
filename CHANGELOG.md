# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] 

### Changed
- Upgraded netCDF4 from 1.7.3 to 1.7.6 and cftime from 1.6.5 to 1.6.7 in `uv.lock`. netCDF4 1.7.3's compiled extension raised `RuntimeWarning: numpy.ndarray size changed, may indicate binary incompatibility` the first time a NetCDF file was written; 1.7.6 doesn't. The warning didn't affect results.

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
