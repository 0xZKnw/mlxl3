"""The engine's conversion trellis shaders: frozen ported search, generated packed variants."""

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "native/shaders"
# SHA-256 of each ported search below its two header lines, taken on 2026-12-08 while
# the shaders still equalled the MLX kernels they were generated from (that test passed
# on origin/main ccf6c63da; opti.md CONVERT-INDEP-20261208). An intended change to a
# search must update its digest and replay tests/physical_native_trellis_kernels.py.
PORTED = {
    2: "7b7041fa620f24bbe74cd56de4e65f2ea64362abe225e1d441bc4ecb9054a4cc",
    3: "04aca6a64891d1d613ef5a8720be6890e6f8e8af9638d1fb5091182d528070fc",
    4: "73661477085e7ca070f176c4724d604d751a2711727fb3c142ef06723dd235c5",
    5: "22d821e0af837a6b8853b452f2b7d609df4cddb859007c17d3968a8655acfa12",
    6: "efb4ddc919312d06d609c3de535fcc0acc11068b118b902f6c5c2a3de79d2a1c",
    7: "887631bde27fc818bc00ed1ffd6b9ee5465582b629a684dabca02012af4d0693",
    8: "e2ed4c4e40adda6bc1115bdec324889934c7b3b08a84f8b75087aaa0ea3b472c",
}


def ported(k):
    return (SHADERS / f"quantize_tiles_k{k}.metal").read_text()


def test_ported_searches_keep_their_frozen_bodies_and_layout():
    for k, digest in PORTED.items():
        text = ported(k)
        body = "".join(text.splitlines(keepends=True)[2:])
        assert hashlib.sha256(body.encode()).hexdigest() == digest, k
        assert text.count("MLXL3_QUANT_DECODE(") == 3 and "dq_cw" not in text
        assert ("sorted_values [[buffer(5)]]" in text) == (k >= 7)
    # Compact 8-bit fresh-label backpointers exactly where the search uses them.
    assert [k for k in PORTED if "device uchar* temp_edges" in ported(k)] == [2, 3, 5, 6]


def test_packed_trellis_shaders_are_current_and_keep_the_ported_arithmetic():
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_packed_trellis_shaders as packed

    for k, (width, bits) in packed.LAYOUT.items():
        text = packed.packed(k)
        assert (SHADERS / f"quantize_tiles_packed_k{k}.metal").read_text() == text
        source = ported(k)
        # Same searches: every candidate update and cost store of the ported kernel survives.
        for line in source.splitlines():
            if "select(pred" in line or "= min(best" in line or "half2(best" in line:
                assert line in text
        assert text.count("MLXL3_QUANT_DECODE(") == source.count("MLXL3_QUANT_DECODE(")
        assert "uchar(128)" not in text and "ushort(best_pred)" not in text
        assert f"#define PACK_BITS {bits}u" in text and "tile_flags[tile]" in text
        assert text.count("if (pass == 1u || ri < 128u)") == 1
        assert text.count("saturated = true") == 1


def test_packed_trellis_generator_rejects_an_unexpected_ported_kernel(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_packed_trellis_shaders as packed

    source = ported(2)
    (tmp_path / "quantize_tiles_k2.metal").write_text(
        source.replace("fresh == 128u", "fresh == 129u")
    )
    monkeypatch.setattr(packed, "SHADERS", tmp_path)
    with pytest.raises(RuntimeError, match="traceback read"):
        packed.packed(2)


def test_a_changed_search_body_fails_its_digest(tmp_path, monkeypatch):
    text = ported(4).replace("float best = H_INF_F;", "float best = H_INF_F * 0.5f;", 1)
    assert text != ported(4)
    (tmp_path / "quantize_tiles_k4.metal").write_text(text)
    monkeypatch.setattr(sys.modules[__name__], "SHADERS", tmp_path)
    body = "".join(ported(4).splitlines(keepends=True)[2:])
    assert hashlib.sha256(body.encode()).hexdigest() != PORTED[4]
