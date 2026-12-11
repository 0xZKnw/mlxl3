# Contrôles Metal sur l’Apple M5

Les sorties ci-dessous proviennent du binaire de tests en release MLX et chat dont le SHA-256 est `06a06be9098a9398bb592f4c6df68d4a8e5ff8974612fdbde73704637d538d5e`. La comparaison A et B est interne à chaque format. Les commandes et les modèles sont dans le [protocole](reproduction.md).

## ex-qual3.log

```text
running 4 tests
test trellis::exlr8::experts::tests::qwen4_k2_checkpoint_routed_experts_match_scalar ... Qwen4 K2 L0, 3 experts and 2x8 routes, 4096 finite outputs, max abs error 0.00000015714430301461135 before FP16 vs FP64, 12 final half-rounding differences vs FP64
ok
test trellis::exlr8::experts::tests::qwen4_k2_routed_experts_match_independent_scalar ... ok
test trellis::linear::tests::exlr8_published_tiles ... ok
test trellis::q4_dense::tests::q4_projection_rows_equal_scalar ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 1380 filtered out; finished in 0.46s
```

## fq-qual3.log

```text
running 4 tests
test trellis::fitq::experts::tests::real_qwen4_routes_match_reference ... FITQ layer 0 rows=1 relative L2=0, max abs=0, peak=0.8676758
FITQ layer 0 rows=33 relative L2=0, max abs=0, peak=1.484375
ok
test trellis::fitq::gpu::tests::original_basis_projections_and_lookup_rows ... ok
test trellis::fitq::gpu::tests::published_fitq_vectors ... ok
test trellis::q4_dense::tests::q4_projection_rows_equal_scalar ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 1380 filtered out; finished in 30.09s
```

## digest-ex-A3.log

```text
running 1 test
test qwen4_moe::tests::ar_digest_for_cross_build_comparison ... AR-DIGEST prompt=37 logits_bytes=11919360 arrays=101 state_bytes=65971792 digest=d91b3805148f1d3c tokens=[70, 13, 198, 2, 220, 17, 13, 17, 13, 18, 13, 17, 13, 18, 13, 18, 13, 18, 13, 18, 13, 18, 13, 18]
AR-DIGEST prompt=600 logits_bytes=11919360 arrays=101 state_bytes=77862992 digest=7fef297ad915ff5e tokens=[13897, 38856, 34229, 937, 300, 15699, 5583, 34, 597, 220, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16]
AR-DIGEST prompt=2600 logits_bytes=11919360 arrays=101 state_bytes=120102992 digest=01bd5702e5c7472c tokens=[81, 2692, 425, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607]
ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1383 filtered out; finished in 307.54s
```

## digest-ex-B3.log

```text
running 2 tests
test qwen4_moe::tests::ar_digest_for_cross_build_comparison ... AR-DIGEST prompt=37 logits_bytes=11919360 arrays=101 state_bytes=65971792 digest=d91b3805148f1d3c tokens=[70, 13, 198, 2, 220, 17, 13, 17, 13, 18, 13, 17, 13, 18, 13, 18, 13, 18, 13, 18, 13, 18, 13, 18]
AR-DIGEST prompt=600 logits_bytes=11919360 arrays=101 state_bytes=77862992 digest=7fef297ad915ff5e tokens=[13897, 38856, 34229, 937, 300, 15699, 5583, 34, 597, 220, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16]
AR-DIGEST prompt=2600 logits_bytes=11919360 arrays=101 state_bytes=120102992 digest=01bd5702e5c7472c tokens=[81, 2692, 425, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607, 1091, 607]
ok
test qwen4_moe::tests::batched_chunked_and_serial_prefill_agree ... dense: serial vs batched last row: max |diff| 1.109, KL 1.87e-3, same top-1 true
ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 1382 filtered out; finished in 173.37s
```

## digest-fq-A3.log

```text
running 1 test
test qwen4_moe::tests::ar_digest_for_cross_build_comparison ... AR-DIGEST prompt=37 logits_bytes=11919360 arrays=101 state_bytes=65971792 digest=a9eac85be562c023 tokens=[70, 13, 198, 2, 220, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17]
AR-DIGEST prompt=600 logits_bytes=11919360 arrays=101 state_bytes=77862992 digest=524f358c874a41ec tokens=[13897, 38856, 34229, 937, 300, 15699, 5583, 34, 597, 26, 220, 16, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15]
AR-DIGEST prompt=2600 logits_bytes=11919360 arrays=101 state_bytes=120102992 digest=714b9b0abd81ad7b tokens=[926, 8921, 75, 391, 62, 220, 16, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15]
ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1383 filtered out; finished in 286.47s
```

## digest-fq-B3.log

```text
running 2 tests
test qwen4_moe::tests::ar_digest_for_cross_build_comparison ... AR-DIGEST prompt=37 logits_bytes=11919360 arrays=101 state_bytes=65971792 digest=a9eac85be562c023 tokens=[70, 13, 198, 2, 220, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17, 13, 17]
AR-DIGEST prompt=600 logits_bytes=11919360 arrays=101 state_bytes=77862992 digest=524f358c874a41ec tokens=[13897, 38856, 34229, 937, 300, 15699, 5583, 34, 597, 26, 220, 16, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15]
AR-DIGEST prompt=2600 logits_bytes=11919360 arrays=101 state_bytes=120102992 digest=714b9b0abd81ad7b tokens=[926, 8921, 75, 391, 62, 220, 16, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15]
ok
test qwen4_moe::tests::batched_chunked_and_serial_prefill_agree ... dense: serial vs batched last row: max |diff| 2.652, KL 1.65e-2, same top-1 true
ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 1382 filtered out; finished in 222.48s
```
