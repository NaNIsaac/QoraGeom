# Installation

QoraGeom 0.2.0 is available from [PyPI](https://pypi.org/project/qorageom/).
It requires Python 3.13 or later and installs NumPy and SciPy.
Inside an existing uv project, use `uv add qorageom`.

For development, clone the repository and run `uv run --group dev pytest -q tests`.
The BCDI reconstruction example additionally uses the `examples` dependency group.
