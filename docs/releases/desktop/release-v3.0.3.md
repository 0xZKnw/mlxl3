# Trellis Desktop 3.0.3 · build 139

**Mistral 5 Nano in Agent requires Engine 2.0.69 or later.** The bundled 2.0.68 engine rejects Agent’s tool catalog even when MCP is off. Update the engine separately in Settings → Updates and resend the message. Keep your existing model download.

## Direct bridge fixes

- In 3.0.2, a saved MCP preference could interrupt a plain text conversation before the first token. Desktop now skips the MCP connection and sends a text-only request to Nano. This also covers a message sent while the model is loading.
- Both chat menus show that MCP is unavailable for this model. Switching back to a compatible model restores the saved selection.

## Installation and compatibility

Use the Desktop updater or [download the Apple Silicon DMG](https://github.com/0xZKnw/trellis/releases/download/v3.0.3/MLXL3-Desktop-v3.0.3-b139-Apple-Silicon.dmg). Requires macOS 26.2 or later. The Mac app is ad-hoc signed and not notarized. Users of v2 or earlier previews should follow the [manual upgrade instructions](https://github.com/0xZKnw/trellis/releases/tag/v3.0.0).

Engine **2.0.68** is bundled unchanged from [Desktop 3.0.2](https://github.com/0xZKnw/trellis/releases/tag/v3.0.2). **Automatic** context allows 131,072 tokens including the reply. MTP remains off for Nano. Nano requires the Mac MLX engine. The [Windows x64 installer](https://github.com/0xZKnw/trellis/releases/download/v3.0.3/MLXL3-Desktop-v3.0.3-Windows-x64-setup.exe) uses the existing Windows runtime.

## Verification and limits

The French greeting that failed in 3.0.2 received a complete reply through the direct bridge with MCP enabled in preferences. That test used a demo state which bypassed pi. A subsequent run with pi reproduced the failure on 3.0.3 and Engine 2.0.68. The physical test used the mounted DMG’s engine and the [Henk0o 2.045 bpw checkpoint](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962). No performance changes were made or benchmarked.

The local Rune suite passed 376 tests with 33 opt-in tests skipped. The physical Nano test ran separately. Headless checks covered both menus and switching back to Qwen. Kani checked the MCP selector for Nano, Qwen4 MoE and an empty model type with an unwind bound of 16.

The [Windows release workflow](https://github.com/0xZKnw/trellis/actions/runs/50361684547) passed on its second attempt after an MCP streaming timeout. The downloaded installer and Mac DMG matched their checksums. Windows GPU inference was not tested.

## Artifacts

- Desktop source [`0947b20e9cfffe837cd6882840559141a35f6542`](https://github.com/0xZKnw/trellis/commit/0947b20e9cfffe837cd6882840559141a35f6542), tag `v3.0.3`.
- Bundled Engine 2.0.68 from [`35a94ac3766d9d23da5e5e705cd30ea5fd598d4d`](https://github.com/0xZKnw/trellis/commit/35a94ac3766d9d23da5e5e705cd30ea5fd598d4d), executable `mlxl3` (18,227,264 bytes), SHA-256 `f56e64e3a904bb43accbb33061ecc9348493e9dd1738bf5f09095219139525c4`.
- `MLXL3-Desktop-v3.0.3-b139-Apple-Silicon.dmg` (165,648,747 bytes), SHA-256 `df544c73243ee20480e949be758ebad57fe70dd31e71b6dcd9286511c4b88a7a`.
- `MLXL3-Desktop-v3.0.3-b139-Apple-Silicon.dmg.sha256` (110 bytes), SHA-256 `90035f9adc83541e4d36ed975bb9fb677a12801d88ab237d4ba06d4390e77ef0`.
- `MLXL3-Desktop-v3.0.3-Windows-x64-setup.exe` (26,015,402 bytes), SHA-256 `8e0a2d78b7be3131e597521e3734ed725860e1038a1b207a1bfd721c7e4b3ed0`.
- `MLXL3-Desktop-v3.0.3-Windows-x64-setup.exe.sha256` (108 bytes), SHA-256 `c8838331887a4b59baeb2e034f3f86b3595843cb2e260f81ff861ac316a36852`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the Desktop fix and Mac validation, [HENK0O](https://github.com/HENK0O) for the quantized checkpoint, [Mistral AI](https://huggingface.co/mistralai) for NemoChonk, [Apple MLX](https://github.com/ml-explore/mlx) for inference and [Rune](https://github.com/anomalyco/rune) for the Mac interface.
