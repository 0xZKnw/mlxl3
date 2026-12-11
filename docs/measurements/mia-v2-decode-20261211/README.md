# Mia v2 decode on Apple M5, 11 December 2026

[The campaign record](campaign.json) contains the per-seed measurements, source hashes, qualification runs and initial failures. Each block has its own engine process, warm-up and power/thermal readings. `baseline` combines blocks 1 and 4. `candidate` combines blocks 2 and 3. Medians use all eight engine-reported decode rates per variant. The weighted rate divides the total number of tokens after the first token by total decode time. Each of the two rows of paired deltas compares the same four seeds in neighbouring control and candidate blocks.

## Results

On the 3,243-token Agent prompt with MTP depth 1, enabling both changes increased median decode from 32.21 to 35.94 tok/s (+11.60%). Each variant was timed 16 times across two opposite crossover orders. All 16 same-seed comparisons favoured the combination. The two series gave +11.46% and +12.06% separately. The median change for MUL1 alone was +3.30% and +3.55% in the two orders. Adding HC to MUL1 gave −1.99% and +8.01%. The HC-only attribution varies across runs. The JSON field `balanced_summary` pools each pair of orders using the same control and candidate orientation.

The local candidate uses MUL1 by default. Set `MLXL3_MIA_V2_HC=1` in the candidate engine's environment for fused two-row verification. Select MTP depth 1 in the request. All three engines generated the same per-seed outputs and matched on the acceptance counts. The installed Desktop application was outside the deployment scope of this campaign.

## Reproduce the workload

Run commands from the repository root with Python 3.9 or later and a release binary linked against MLX 0.32.2. Use the checkpoint revision and binary options recorded in the JSON. The original machine used the MLX libraries bundled with Desktop beta 2. Build from the baseline and candidate revisions with `cargo build --locked --release --features mlx,chat --bin mlxl3-rs`. Save each resulting executable with its own name.

Supply the original request locally via `--input request.json` and the installed checkpoint directory via `--model MODEL_DIR`. The input file can contain the two normalized OpenAI `messages` and the `tools` array, or the pi system event's `sections` and `toolsAdded` plus the user text as `user`. These fields are private and are omitted from the repository. The driver verifies the canonical input digest and four public checkpoint companion files before loading the model. Replaying this exact workload requires possession of its input. The archived comparisons and calculations can be inspected without it.

```sh
d=docs/measurements/mia-v2-decode-20261211
python3 "$d/measure.py" --model "$MODEL_DIR" --input "$REQUEST" --binary "$ENGINE_A" --mode quality --baseline --label A --out A-q.json
python3 "$d/measure.py" --model "$MODEL_DIR" --input "$REQUEST" --binary "$ENGINE_B" --mode quality --reference A-q.json --label B --out B-q.json
python3 "$d/measure.py" --model "$MODEL_DIR" --input "$REQUEST" --binary "$ENGINE_A" --mode timed --reference A-q.json --label A1 --out A1.json
python3 "$d/measure.py" --model "$MODEL_DIR" --input "$REQUEST" --binary "$ENGINE_B" --mode timed --reference B-q.json --label B1 --out B1.json
python3 "$d/measure.py" --model "$MODEL_DIR" --input "$REQUEST" --binary "$ENGINE_B" --mode timed --reference B-q.json --label B2 --out B2.json
python3 "$d/measure.py" --model "$MODEL_DIR" --input "$REQUEST" --binary "$ENGINE_A" --mode timed --reference A-q.json --label A2 --out A2.json
```

The archived measurements used a local input adapter identified by `driver_sha256` in each block. This portable driver accepts an explicit input and model path. Generate fresh qualification files with the same driver and runtime options used for timing. The check against the historical token hashes is informational. A candidate must match its reference on the recorded hashes, lengths and acceptance counters.

## Archive another crossover

Pass four complete timing reports in actual acquisition order. Each report must identify its matching complete qualification by SHA-256. The recorder checks the hashes, seed order, warmed prefix, matching outputs, variant order and non-overlap before writing the updated JSON atomically. Choose a fresh stage name for another experiment. Work on a copy to preserve the original record.

```sh
cp "$d/campaign.json" repeat.json
python3 "$d/record.py" --report repeat.json --quality A-q.json B-q.json --stage REPEAT A1.json B1.json B2.json A2.json
python3 -m unittest discover -s "$d" -p 'test_*.py'
```
