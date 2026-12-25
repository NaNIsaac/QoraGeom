# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-24

Breaking release: the SPEC parser and the frame loaders are gone; the package is geometry only.

### Removed (breaking)

- `qorageom.spec` (`Spec`, `SpecScan`, `ScanAxis`), `qorageom.io` (`load_mat`, `load_tif_stack`,
  `load_h5`) and `qorageom.geometry_from_spec`. They moved to CXD as `cxd.io`; there are no
  re-exports. Call `rocking_scan_geometry` with the circle readings the reader returns.
- The `h5`, `tiff` and `pandas` extras. Runtime dependencies are numpy and scipy only.

## [0.1.0] - 2026-11-01

First published version, available from PyPI. It holds the photon-energy, 2θ, |q| and d conversions,
detector pixel geometry, the BCDI reciprocal basis for theta, phi and energy scans, the SPEC scan
parser, the diffractometer and detector registries, strain from a wrapped phase, and the `.mat`,
TIFF and HDF5 frame loaders.
