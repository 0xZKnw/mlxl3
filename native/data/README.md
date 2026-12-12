# Engine source data

[qwen36_mtp_vocab.txt](qwen36_mtp_vocab.txt) is the tracked source vocabulary for the Qwen3.6 MTP path. This directory is distinct from model weights and local corpora: [`.gitignore`](../../.gitignore) ignores other files here except for explicit exceptions. MTP paths are in [native/src/](../src/README.md).

[qwen4_mtp_balanced.txt](qwen4_mtp_balanced.txt) contains 905 pairs of decimal token IDs for the optional Qwen4 compact draft head. The first column removes rows from the legacy set and the second adds their replacements. Each column is sorted independently. The final projection still contains 79,616 rows. See the [reproduction script](../../scripts/qwen4_mtp_vocab.py) for the frozen input tree, tokenizer and corpus hashes, and the [Qwen4 validation report](../../docs/measurements/qwen4-mtp-optin-20261212/README.md) for evaluation.
