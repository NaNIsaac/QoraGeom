# Design intent

## Purpose

QoraGeom is the X-ray diffraction geometry library: energy, wavelength, 2θ, |q| and d-spacing,
the lab-frame q of a detector pixel, and the reciprocal-space basis of a BCDI scan. It computes
from numbers and does not read experiment files or reconstruct data.

## Responsibilities

- `geometry`: unit conversions, the per-pixel 2θ map, `pixel_to_q_lab`, detector pose, rotations,
  reciprocal and direct bases with their diagnostics, lab voxel size, resampling to the lab frame
  and the shear correction.
- `diffractometer` and `detector`: the instrument models and their presets (`DIFFRACTOMETERS`,
  `DETECTORS`), including the motor names of each diffractometer.
- `scan_geometry`: `rocking_scan_geometry` and the `ScanGeometry` result it builds from plain
  angles and instrument models.
- `strain`: displacement gradient and strain from a reconstructed phase.

## Boundary

QoraGeom is geometry only. The SPEC parser, the frame loaders and the bridge from a SPEC scan to
`ScanGeometry` are CXD's reader layer (`cxd.io`), as the [project boundary guide](docs/guides/boundary.md)
says. There are no compatibility re-exports.

## Non-goals

- Reading SPEC files, detector frames or HDF5: CXD.
- Phase retrieval: QoraPhase.
- Scan analysis, q-space regridding and viewers: CXD.
- Plotting of any kind.

## Dependencies

Runtime: numpy and scipy only, and no extras. No GUI, plotting or file-format library is imported
by the package. `qoraphase` is in the `examples` group only.

`tests/test_import_boundary.py` checks that no module imports a file-format library and that
`import qorageom` loads none.

## Boundaries to sibling libraries

- CXD: the reader layer (SPEC parser, frame loaders) and everything that analyses a scan. CXD imports QoraGeom; QoraGeom never imports CXD.
- QoraPhase: phase retrieval. QoraGeom supplies the reciprocal basis that maps a detector-frame
  reconstruction to lab or sample axes.
- splotter: has its own SPEC parser, separate from CXD's (see Known gaps).

## Conventions

- Scalar conversions take 2θ in degrees and give |q| in 1/Å with 2π included (`tth_to_q`);
  `pixel_to_q_lab` gives q in 1/Å with 2π included.
- The basis functions (`reciprocal_basis`, `direct_basis` and the others built on them) take
  angles in radians and give q without 2π, in the inverse of the length unit passed in. Because
  the two families differ, a function's docstring states its units.
- `HC_KEV_ANGSTROM` is the CODATA 2018 value of hc.
- Motor names belong to the `Diffractometer` model, next to the geometry they drive.
- `tests/data/scan_geometry_golden.json` pins `rocking_scan_geometry` output for the SPEC-derived cases; a change to the numbers
  is a physics change and is stated in the pull request.
- `tests/test_cross_implementations.py` compares the geometry with other implementations on the
  same inputs; a disagreement is a strict xfail with its reason.

## Criteria for a new feature

- It is diffraction geometry computed from numbers, with no file format inside.
- Runtime dependencies stay numpy and scipy.
- It has a test against a closed form or an independent implementation.
- Units are written in the docstring, and a new instrument preset says where its axes and signs
  come from.
- A change to physical constants, conventions or numbers is stated in the pull request.

## Known gaps

- splotter keeps a SPEC parser of its own, apart from CXD's.
