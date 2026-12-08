# `mlxl3_quantizer` package

- `checkpoint.py`: EXL3 checkpoint inspection and validation.
- `capture.py`: reading the engine's native calibration captures.
- `transforms.py`: the Hadamard transforms used by conversion, as NumPy references.

Conversion is done by the engine's `mlxl3-convert` ([native/](../../native/README.md)). Regression tests are in [tests/](../../tests/README.md). Dependencies are defined in [pyproject.toml](../../pyproject.toml).
