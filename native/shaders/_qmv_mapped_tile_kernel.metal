// Ported from MLXL3's former Python/Metal prototype.
// See THIRD_PARTY_NOTICES.md for attribution and licenses.

// K2 stores 16 transitions in each 32-bit word, high half first.
// Each lane needs its own 16 bits and the preceding half-word on the ring.
#define MIA_LO(lane) ((lane) ^ 1u)
#define MIA_HI(lane) ((((lane) + 31u) & 31u) ^ 1u)
#ifndef MIA_STREAM_INDEX_ONLY
#ifndef MLXL3_QMV_MB
#define MLXL3_QMV_MB 1u
#endif

#ifndef MLXL3_SLOT_MAJOR
#define MLXL3_SLOT_MAJOR 0
#endif

#ifndef MLXL3_REFERENCE_ACCUMULATION
#define MLXL3_REFERENCE_ACCUMULATION 0
#endif

#ifndef MLXL3_SKIP_SHARED
#define MLXL3_SKIP_SHARED 0
#endif

// ENGINE-2026-12-04-QWEN4-FRAC-TRELLIS: half-integer bitrate K + 0.5 (ExLlamaV3 fractional trellis, MASK 0xAAAA):
// even positions carry K bits and odd positions K + 1, a pair `MLXL3_K_PAIR` = 2K + 1 bits, a tile 128 pairs.
#ifndef MLXL3_K_HALF
#define MLXL3_K_HALF 0
#endif

// INVARIANT-2026-11-24-INK2M-L3-2: in plan mode (`MLXL3_GROUPED_PLAN`, with `MLXL3_GROUPED_ROUTES`), `tile_sub`
// holds chunks {members 0..MB, member routes[MB]} built on the GPU; a threadgroup serves one chunk and skips the
// rows past its member count (loops stay unrolled), reads and writes the member routes' own rows.
#ifndef MLXL3_GROUPED_PLAN
#define MLXL3_GROUPED_PLAN 0
#endif
// INVARIANT-2026-11-25-INK2M-L3-3: with `MLXL3_PLAN_EXACT` every used chunk has exactly MB members (one launch
// per member count, chunk lists {MB or 0, member routes[MB]}), so no row is skipped and the loops unroll fully.
#ifndef MLXL3_PLAN_EXACT
#define MLXL3_PLAN_EXACT 0
#endif
#if MLXL3_GROUPED_PLAN && !MLXL3_PLAN_EXACT
#define MLXL3_PLAN_SKIP if (batch_row >= plan_members) continue;
#else
#define MLXL3_PLAN_SKIP
#endif

            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint simd = simdgroup_index_in_threadgroup;
            uint tile_group = threadgroup_position_in_grid.x;
            uint local_tile = tile_group * MLXL3_QMV_NT;
            uint row_base = 0u;
#if MLXL3_BATCH_ROWS
            row_base = threadgroup_position_in_grid.y * MLXL3_QMV_MB;
#endif
            uint split = threadgroup_position_in_grid.z;
            threadgroup float partials
                [MLXL3_QMV_MB][MLXL3_QMV_SG][MLXL3_QMV_NT * 16u];
#if MLXL3_REFERENCE_ACCUMULATION
            threadgroup float reference_partials[MLXL3_QMV_MB][MLXL3_QMV_NT][MLXL3_QMV_SG][256];
#endif

#if MLXL3_K3_WINDOW_DECODE
            int k3_bit_end = int((lane * 8u + 257u) * 3u + 21u);
            int k3_word_end = (k3_bit_end - 1) / 32;
            uint k3_word1 = uint(k3_word_end) % uint(PACKED_U32);
            uint k3_word0 = uint((k3_bit_end - 21 - 16) / 32) % uint(PACKED_U32);
            uint k3_shift = uint((k3_word_end + 1) * 32 - k3_bit_end);
#elif MLXL3_MIA_STREAM
            // Half-word addresses are computed directly from the lane.
#elif MLXL3_K2_PAIR
            uint k2_word = lane >> 1u;
            uint k2_shift = (lane & 1u) == 0u ? 16u : 0u;
#else
            uint word0[2];
            uint word1[2];
            uint shifts[2];
            for (uint group = 0u; group < 2u; ++group) {
                uint first = lane * 8u + group * 4u;
#if MLXL3_K_HALF
                // the group's last position first + 3 is odd: its window ends with pair (first + 4) / 2
                int end = int((first + 4u) / 2u) * MLXL3_K_PAIR + 128 * MLXL3_K_PAIR;
#else
                int end = int(first + 4u) * K + 256 * K;
#endif
                int last_word = (end - 1) / 32;
                word1[group] = uint(last_word) % uint(PACKED_U32);
                word0[group] = uint(last_word - 1) % uint(PACKED_U32);
                shifts[group] = uint((last_word + 1) * 32 - end);
            }
#endif

            float acc[MLXL3_QMV_MB][MLXL3_QMV_NT][8];
            for (uint batch_row = 0u; batch_row < MLXL3_QMV_MB; ++batch_row) {
                for (uint output_tile = 0u; output_tile < MLXL3_QMV_NT; ++output_tile) {
                    for (uint j = 0u; j < 8u; ++j) {
                        acc[batch_row][output_tile][j] = 0.0f;
                    }
                }
            }
            uint tiles_per_split =
                (uint(TILES_K) + uint(N_SPLITS) - 1u) / uint(N_SPLITS);
            uint tile_begin = split * tiles_per_split;
            uint tile_end = min(tile_begin + tiles_per_split, uint(TILES_K));
            uint sub;
#if MLXL3_GROUPED_ROUTES
            uint original_rows[MLXL3_QMV_MB];
            uint compact_rows[MLXL3_QMV_MB];
#endif
            uint tile_ns[MLXL3_QMV_NT];
#if MLXL3_GROUPED_PLAN
            uint plan_members = MLXL3_QMV_MB;
#endif
#if MLXL3_GROUPED_ROUTES
            // DFLASH2-2026-11-24-INK2M-P4-1: first local output tile of this threadgroup (equal to tile_ns[0] for
            // slot-major banks; expert-concatenated banks hold the expert's offset in tile_ns instead)
            uint grouped_tile0 = 0u;
#endif
            if (EXPERT_MAP) {
                uint groups_per_row = uint(OUTPUT_TILES) / MLXL3_QMV_NT;
                sub = tile_group / groups_per_row;
                uint group_in_row = tile_group - sub * groups_per_row;
                uint route = sub / uint(ROUTING_REPEAT);
                uint projection = sub - route * uint(ROUTING_REPEAT);
#if MLXL3_GROUPED_PLAN
                plan_members = tile_sub[route * (MLXL3_QMV_MB + 1u)];
                if (plan_members == 0u) {
                    return;
                }
                for (uint batch_row = 0u; batch_row < MLXL3_QMV_MB; ++batch_row) {
                    uint member = tile_sub[route * (MLXL3_QMV_MB + 1u) + 1u + min(batch_row, plan_members - 1u)];
                    original_rows[batch_row] = member * uint(ROUTING_REPEAT) + projection;
                    compact_rows[batch_row] = original_rows[batch_row];
                }
                sub = original_rows[0];
                grouped_tile0 = group_in_row * MLXL3_QMV_NT;
#elif MLXL3_GROUPED_ROUTES
                for (uint batch_row = 0u; batch_row < MLXL3_QMV_MB; ++batch_row) {
                    original_rows[batch_row] = tile_sub[route * MLXL3_QMV_MB + batch_row] * uint(ROUTING_REPEAT) + projection;
                    compact_rows[batch_row] = (route * MLXL3_QMV_MB + batch_row) * uint(ROUTING_REPEAT) + projection;
                }
                sub = original_rows[0];
                grouped_tile0 = group_in_row * MLXL3_QMV_NT;
#endif
                uint source_base =
#if MLXL3_SLOT_MAJOR || MLXL3_BANK_MAJOR
                    group_in_row * MLXL3_QMV_NT;
#else
                    tile_map[sub / uint(ROUTING_REPEAT)] * uint(OUTPUT_TILES)
                    + projection * uint(PROJECTION_STRIDE_TILES)
                    + group_in_row * MLXL3_QMV_NT;
#endif
                for (
                    uint output_tile = 0u;
                    output_tile < MLXL3_QMV_NT;
                    ++output_tile
                ) {
                    tile_ns[output_tile] = source_base + output_tile;
                }
            } else {
                sub = tile_sub[local_tile];
                for (
                    uint output_tile = 0u;
                    output_tile < MLXL3_QMV_NT;
                    ++output_tile
                ) {
                    uint tile_offset = local_tile + output_tile;
                    tile_ns[output_tile] =
                        IDENTITY_MAP ? tile_offset : tile_map[tile_offset];
                }
            }
#if MLXL3_SKIP_SHARED
            // DFLASH2-2026-11-24-INK2M-P4-2: a route computed by the grouped TensorOps kernel writes zeros here
            if (tile_sub[sub / uint(ROUTING_REPEAT)] != 0u) {
                if (tid < 16u * MLXL3_QMV_NT) {
                    yhat[split * uint(LOCAL_OUTPUT_DIMS) + local_tile * 16u + tid] = 0.0f;
                }
                return;
            }
#endif
#if MLXL3_MASKED_SLOTS
            if (tile_map[sub / uint(ROUTING_REPEAT)] >= uint(MLXL3_SLOT_CAPACITY)) {
                if (tid < 16u * MLXL3_QMV_NT) {
                    yhat[split * uint(LOCAL_OUTPUT_DIMS) + local_tile * 16u + tid] = 0.0f;
                }
                return;
            }
#endif
            for (
                uint tile_k = tile_begin + simd;
                tile_k < tile_end;
                tile_k += MLXL3_QMV_SG
            ) {
                // Output rows are 128-aligned, so both tiles in a pair use
                // the same transformed activation row.
                float x_values[MLXL3_QMV_MB][4];
                for (uint batch_row = 0u; batch_row < MLXL3_QMV_MB; ++batch_row) {
                    MLXL3_PLAN_SKIP
#if defined(MLXL3_QMV_LANE_ORDER) && MLXL3_QMV_LANE_ORDER
                    // MLXL3_Q27_LANE_INPUT_PERMUTED
                    half4 x_quad(0);
#if MLXL3_BATCH_ROWS
                    if (row_base + batch_row < uint(MLXL3_MATRIX_ROWS)) {
#endif
                    const device half4* x_quads = reinterpret_cast<const device half4*>(
                        xhat
#if MLXL3_BATCH_ROWS
                        + (row_base + batch_row) * uint(GROUPS) * uint(INPUT_DIMS)
#endif
#if MLXL3_GROUPED_ROUTES
                        + original_rows[batch_row] * uint(INPUT_DIMS) + tile_k * 16u
#else
#if MLXL3_SHARED_INPUT
                        + (sub / 16u) * uint(INPUT_DIMS) + tile_k * 16u
#else
                        + sub * uint(INPUT_DIMS) + tile_k * 16u
#endif
#endif
                    );
                    x_quad = x_quads[lane & 3u];
#if MLXL3_BATCH_ROWS
                    }
#endif
                    x_values[batch_row][0] = float(x_quad.x);
                    x_values[batch_row][1] = float(x_quad.y);
                    x_values[batch_row][2] = float(x_quad.z);
                    x_values[batch_row][3] = float(x_quad.w);
#else
                    half2 x_pair(0);
#if MLXL3_BATCH_ROWS
                    if (row_base + batch_row < uint(MLXL3_MATRIX_ROWS)) {
#endif
                    const device half2* x_pairs = reinterpret_cast<const device half2*>(
                        xhat
#if MLXL3_BATCH_ROWS
                        + (row_base + batch_row) * uint(GROUPS) * uint(INPUT_DIMS)
#endif
#if MLXL3_GROUPED_ROUTES
                        + original_rows[batch_row] * uint(INPUT_DIMS)
#else
                        + sub * uint(INPUT_DIMS)
#endif
                        + tile_k * 16u
                    );
                    x_pair = x_pairs[lane & 7u];
#if MLXL3_BATCH_ROWS
                    }
#endif
                    half2 x_pair0 = simd_shuffle(x_pair, ushort(lane & 3u));
                    half2 x_pair1 = simd_shuffle(x_pair, ushort((lane & 3u) + 4u));
                    x_values[batch_row][0] = float(x_pair0.x);
                    x_values[batch_row][1] = float(x_pair0.y);
                    x_values[batch_row][2] = float(x_pair1.x);
                    x_values[batch_row][3] = float(x_pair1.y);
#endif
                }
                for (
                    uint output_tile = 0u;
                    output_tile < MLXL3_QMV_NT;
                    ++output_tile
                ) {
                    const device uint* words = trellis +
#if MLXL3_SLOT_MAJOR || MLXL3_BANK_MAJOR
                        ((tile_map[sub / uint(ROUTING_REPEAT)] * uint(ROUTING_REPEAT)
                            + sub % uint(ROUTING_REPEAT)) * uint(TILES_K) * uint(TILES_N)
                            + tile_k * uint(TILES_N) + tile_ns[output_tile])
#else
                        (tile_k * uint(TILES_N) + tile_ns[output_tile])
#endif
                        * uint(PACKED_U32);
#if MLXL3_K3_WINDOW_DECODE
                    ulong merged = (ulong(words[k3_word0]) << 32)
                        | ulong(words[k3_word1]);
                    uint codewords[8];
                    uint window7 = uint(merged >> k3_shift);
                    codewords[7] = window7;
                    codewords[6] = window7 >> 3u;
                    codewords[5] = window7 >> 6u;
                    codewords[4] = window7 >> 9u;
                    uint window3 = uint(merged >> (k3_shift + 12u));
                    codewords[3] = window3;
                    codewords[2] = window3 >> 3u;
                    codewords[1] = window3 >> 6u;
                    codewords[0] = window3 >> 9u;
#if MLXL3_GROUPED_ROUTES
                    float decoded8[8];
                    for (uint j = 0u; j < 8u; ++j) {
                        decoded8[j] = float(mlxl3_decode_codeword(codewords[j], CB));
                    }
#endif
                    for (uint batch_row = 0u; batch_row < MLXL3_QMV_MB; ++batch_row) {
                        MLXL3_PLAN_SKIP
                        for (uint j = 0u; j < 8u; ++j) {
                            acc[batch_row][output_tile][j] = fma(
                                x_values[batch_row][j & 3u],
#if MLXL3_GROUPED_ROUTES
                                decoded8[j],
#else
                                float(mlxl3_decode_codeword(codewords[j], CB)),
#endif
                                acc[batch_row][output_tile][j]
                            );
                        }
                    }
#else
#if MLXL3_MIA_STREAM
                    const device ushort* halves = reinterpret_cast<const device ushort*>(words);
                    uint window8 = uint(halves[MIA_LO(lane)]) | (uint(halves[MIA_HI(lane)]) << 16u);
#elif MLXL3_K2_PAIR
                    // The eight transitions of a lane occupy exactly half a word.
                    ulong pair = (ulong(words[(k2_word + 15u) & 15u]) << 32u) | words[k2_word];
#endif
                    for (uint group = 0u; group < 2u; ++group) {
#if MLXL3_MIA_STREAM
                        uint window = window8 >> (8u - group * 8u);
#else
#if MLXL3_K2_PAIR
                        ulong merged = pair;
                        uint shift = k2_shift + (1u - group) * 8u;
#else
                        ulong merged = (ulong(words[word0[group]]) << 32) |
                                       ulong(words[word1[group]]);
                        uint shift = shifts[group];
#endif
                        uint window = uint(merged >> shift);
#endif
#if MLXL3_K_HALF
                        // positions 3, 2, 1, 0 of the group carry K + 1, K, K + 1 bits after window 0's end
                        uint cw3 = window & 0xffffu;
                        uint cw2 = (window >> (MLXL3_K_BITS + 1u)) & 0xffffu;
                        uint cw1 = (window >> (2u * MLXL3_K_BITS + 1u)) & 0xffffu;
                        uint cw0 = (window >> (3u * MLXL3_K_BITS + 2u)) & 0xffffu;
#else
                        uint cw3 = window & 0xffffu;
                        uint cw2 = (window >> MLXL3_K_BITS) & 0xffffu;
                        uint cw1 = (window >> (2u * MLXL3_K_BITS)) & 0xffffu;
#if MLXL3_MIA_STREAM
                        uint cw0 = (window >> (3u * MLXL3_K_BITS)) & 0xffffu;
#else
                        uint cw0 = MLXL3_K_BITS <= 5u
                            ? (window >> (3u * MLXL3_K_BITS)) & 0xffffu
                            : uint(merged >> (shift + 3u * MLXL3_K_BITS)) & 0xffffu;
#endif
#endif
#if MLXL3_GROUPED_ROUTES
                        float decoded[4] = {
                            float(mlxl3_decode_codeword(cw0, CB)),
                            float(mlxl3_decode_codeword(cw1, CB)),
                            float(mlxl3_decode_codeword(cw2, CB)),
                            float(mlxl3_decode_codeword(cw3, CB))
                        };
#endif
                        for (uint batch_row = 0u; batch_row < MLXL3_QMV_MB; ++batch_row) {
                            MLXL3_PLAN_SKIP
                            uint j = group * 4u;
                            acc[batch_row][output_tile][j] = fma(
                                x_values[batch_row][0],
#if MLXL3_GROUPED_ROUTES
                                decoded[0],
#else
                                float(mlxl3_decode_codeword(cw0, CB)),
#endif
                                acc[batch_row][output_tile][j]
                            );
                            acc[batch_row][output_tile][j + 1u] = fma(
                                x_values[batch_row][1],
#if MLXL3_GROUPED_ROUTES
                                decoded[1],
#else
                                float(mlxl3_decode_codeword(cw1, CB)),
#endif
                                acc[batch_row][output_tile][j + 1u]
                            );
                            acc[batch_row][output_tile][j + 2u] = fma(
                                x_values[batch_row][2],
#if MLXL3_GROUPED_ROUTES
                                decoded[2],
#else
                                float(mlxl3_decode_codeword(cw2, CB)),
#endif
                                acc[batch_row][output_tile][j + 2u]
                            );
                            acc[batch_row][output_tile][j + 3u] = fma(
                                x_values[batch_row][3],
#if MLXL3_GROUPED_ROUTES
                                decoded[3],
#else
                                float(mlxl3_decode_codeword(cw3, CB)),
#endif
                                acc[batch_row][output_tile][j + 3u]
                            );
                        }
                    }
#endif
                }
            }

            for (uint batch_row = 0u; batch_row < MLXL3_QMV_MB; ++batch_row) {
                MLXL3_PLAN_SKIP
                for (uint output_tile = 0u; output_tile < MLXL3_QMV_NT; ++output_tile) {
#if MLXL3_REFERENCE_ACCUMULATION
                    for (uint j = 0u; j < 8u; ++j) {
                        reference_partials[batch_row][output_tile][simd][mlxl3_reference_positions[lane * 8u + j]] = acc[batch_row][output_tile][j];
                    }
#else
                    float column0 = quad_sum(
                        acc[batch_row][output_tile][0] + acc[batch_row][output_tile][1]
                    ) + quad_sum(
                        acc[batch_row][output_tile][2] + acc[batch_row][output_tile][3]
                    );
                    float column1 = quad_sum(
                        acc[batch_row][output_tile][4] + acc[batch_row][output_tile][5]
                    ) + quad_sum(
                        acc[batch_row][output_tile][6] + acc[batch_row][output_tile][7]
                    );
                    if ((lane & 3u) == 0u) {
                        uint column = lane >> 2u;
                        partials[batch_row][simd][output_tile * 16u + column] = column0;
                        partials[batch_row][simd][output_tile * 16u + column + 8u] = column1;
                    }
#endif
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint batch_row = 0u; batch_row < MLXL3_QMV_MB; ++batch_row) {
                MLXL3_PLAN_SKIP
                if (tid < 16u * MLXL3_QMV_NT) {
#if MLXL3_BATCH_ROWS
                    if (row_base + batch_row >= uint(MLXL3_MATRIX_ROWS)) continue;
#endif
                    uint output_tile = tid >> 4u;
                    uint column = tid & 15u;
                    float sum = 0.0f;
#if MLXL3_REFERENCE_ACCUMULATION
                    for (uint r = 0u; r < 16u; ++r) {
                        for (uint group = 0u; group < MLXL3_QMV_SG; ++group) {
                            sum += reference_partials[batch_row][output_tile][group][r * 16u + column];
                        }
                    }
#else
                    for (uint group = 0u; group < MLXL3_QMV_SG; ++group) {
                        sum += partials[batch_row][group][output_tile * 16u + column];
                    }
#endif
                    yhat[
#if MLXL3_GROUPED_ROUTES
                        split * uint(MLXL3_GROUP_OUTPUT_DIMS)
                        + compact_rows[batch_row] * uint(OUTPUT_TILES) * 16u
                        + ((grouped_tile0 + output_tile) * 16u) + column
#else
                        ((row_base + batch_row) * uint(N_SPLITS) + split)
                        * uint(LOCAL_OUTPUT_DIMS)
                        + (local_tile + output_tile) * 16u + column
#endif
                    ] = sum;
                }
            }
#endif // MIA_STREAM_INDEX_ONLY
