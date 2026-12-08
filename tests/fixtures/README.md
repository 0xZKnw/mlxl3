# Test fixtures

- `image-input/`: real images and error cases for Desktop import checks.
- `native-converter-host/`: reference data for host-side transformations.
- `native-quantizer/`: tiles and independent quantization and packing oracles.
- `native-converter/golden.json`: frozen digests of PonyExl3 8e7fa6b's outputs for the physical converter harnesses (`physical_convert_*.py`), recorded in a bit-identical parity run (opti.md, CONVERT-INDEP-20261208).
- Files at this level support cache contracts, Kani, and model-card display checks.
- `qwen4-chat-template.jinja`: chat template of `SourceHat-Labs/Qwen4-35B-A3B-EXL3-2.0bpw` at `d97dfcd4` (Apache-2.0, SHA-256 `33d8fe1c…`), for the reasoning selector check.

These fixtures are test references: do not change their contents or hashes without updating and requalifying the affected oracles. Related tests are in [tests/](../README.md).
