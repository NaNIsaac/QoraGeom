# Project boundary

QoraGeom computes diffraction geometry, coordinates and reciprocal-space quantities from numbers. It
reads no experiment files: the SPEC parser, the detector-frame loaders and the bridge from a SPEC
scan to `ScanGeometry` are in [CXD](https://github.com/NaNIsaac/CXD) (`cxd.io`). Pass the circle
readings, energy and distance those readers return to `rocking_scan_geometry`.
