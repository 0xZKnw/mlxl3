"""Whole-matrix native LDLQ service boundary; physical parity is separate."""

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mlxl3_quantizer import ldlq
from mlxl3_quantizer.ldlq import ldlq_bytes, ldlq_matrix_native

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/MLXL3Studio/Vendor/PonyExl3"))

# The double returns the input as its reconstruction and row-indexed packed words:
# it checks transport, ordering and rejection, never numerical LDLQ.
FAKE = """#!/usr/bin/env python3
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('command');p.add_argument('inner');p.add_argument('factor');p.add_argument('output')
for n in ['rows','cols','k','codebook','buf-rows','feedback-rows','max-scratch-bytes']:p.add_argument('--'+n,type=int)
a=p.parse_args();assert a.command=='ldlq-matrix'
fault=os.environ.get('LDLQ_FAULT','')
if fault=='silent':time.sleep(30)
if fault=='exit':sys.exit(3)
if fault=='invalid':print('not JSON');sys.exit(0)
x=np.fromfile(a.inner,'<f4');l=np.fromfile(a.factor,'<f4')
assert x.size==a.rows*a.cols and l.size==a.rows*a.rows
words=a.rows//16*(a.cols//16)*16*a.k
out=Path(a.output);out.mkdir()
(out/'reconstructed.f32').write_bytes(x.tobytes())
(out/'packed.u16').write_bytes((np.arange(words)%65536).astype('<u2').tobytes())
r={'schema':1,'status':'complete','rows':a.rows,'cols':a.cols,'k':a.k,'codebook':a.codebook,'buf_rows':a.buf_rows,'feedback_rows':a.feedback_rows,'max_scratch_bytes':a.max_scratch_bytes,'values':x.size,'packed_words':words,'arithmetic':'nax-tf32'}
if fault=='foreign':r['rows']+=16
if fault=='bool':r['schema']=True
if fault=='arithmetic':r['arithmetic']='unknown'
if fault=='partial':(out/'packed.u16').write_bytes(b'')
if fault=='nonfinite':(out/'reconstructed.f32').write_bytes(bytes.fromhex('0000c07f')+bytes((x.size-1)*4))
if fault=='symlink':(out/'packed.u16').unlink();(out/'packed.u16').symlink_to(a.inner)
if fault=='extra':(out/'unexpected').write_bytes(b'x')
if fault!='missing-report':(out/'report.json').write_text(json.dumps(r))
if fault=='stdout-flood':sys.stdout.write('x'*100000)
print(json.dumps(r))
"""


@pytest.fixture
def engine(tmp_path):
    path = tmp_path / "engine"
    path.write_text(FAKE.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
    path.chmod(0o755)
    return path


def matrices(rows=32, cols=48):
    inner = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    return inner, np.eye(rows, dtype=np.float32)


def test_file_protocol_preserves_strided_order_shapes_and_dtypes(engine):
    inner, factor = matrices()
    packed, reconstructed = ldlq_matrix_native(inner[:, ::-1], factor, 4, 1, engine=engine)
    assert packed.shape == (2, 3, 64) and packed.dtype == np.dtype("<u2")
    np.testing.assert_array_equal(packed.ravel(), np.arange(384))
    assert reconstructed.dtype == np.dtype("float32")
    np.testing.assert_array_equal(reconstructed, inner[:, ::-1])


@pytest.mark.parametrize(
    "fault",
    [
        "exit",
        "invalid",
        "foreign",
        "bool",
        "arithmetic",
        "partial",
        "nonfinite",
        "symlink",
        "extra",
        "missing-report",
        "stdout-flood",
    ],
)
def test_bad_or_incomplete_child_results_are_never_accepted(engine, monkeypatch, fault):
    monkeypatch.setenv("LDLQ_FAULT", fault)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        ldlq_matrix_native(*matrices(), 4, engine=engine)


def test_timeout_and_cancellation_stop_a_silent_child(engine, monkeypatch):
    monkeypatch.setenv("LDLQ_FAULT", "silent")
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        ldlq_matrix_native(*matrices(), 4, engine=engine, timeout=0.3)
    flag = threading.Event()
    threading.Timer(0.2, flag.set).start()

    def cancel():
        if flag.is_set():
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ldlq_matrix_native(*matrices(), 4, engine=engine, cancel_check=cancel)
    assert time.monotonic() - started < 15


@pytest.mark.parametrize(
    "inner,factor,options",
    [
        (np.zeros((32, 40), np.float32), np.eye(32, dtype=np.float32), {}),
        (np.zeros((32, 48), np.float32), np.eye(16, dtype=np.float32), {}),
        (np.zeros((32, 48), np.float32), np.eye(32, dtype=np.float32), {"k": 9}),
        (np.zeros((32, 48), np.float32), np.eye(32, dtype=np.float32), {"cb": 3}),
        (np.zeros((32, 48), np.float32), np.eye(32, dtype=np.float32), {"feedback_rows": 8}),
        (
            np.zeros((32, 48), np.float32),
            np.eye(32, dtype=np.float32),
            {"buf_size_rows": 16, "feedback_rows": 32},
        ),
        (np.full((32, 48), np.nan, np.float32), np.eye(32, dtype=np.float32), {}),
        (np.zeros((32, 48), np.float32), np.full((32, 32), np.inf, np.float32), {}),
        (np.zeros((32, 48), np.float32), np.eye(32, dtype=np.float32), {"timeout": 0}),
    ],
)
def test_invalid_requests_fail_before_spawning(tmp_path, inner, factor, options):
    marker = tmp_path / "spawned"
    engine = tmp_path / "engine"
    engine.write_text(f"#!/bin/sh\ntouch {marker}\n")
    engine.chmod(0o755)
    arguments = {"k": 4, "cb": 0, **options}
    k, cb = arguments.pop("k"), arguments.pop("cb")
    with pytest.raises(ValueError):
        ldlq_matrix_native(inner, factor, k, cb, engine=engine, **arguments)
    assert not marker.exists()


def test_request_sizes_match_their_contract_at_the_boundaries():
    assert ldlq_bytes(16, 16, 16, 16) == (1024, 1024)
    assert ldlq_bytes(2048, 1536, 128, 16) == (2048 * 1536 * 4, 2048 * 2048 * 4)
    assert ldlq_bytes(32768, 32768, 128, 16) == (1 << 32, 1 << 32)
    for bad in [
        (0, 16, 16, 16),
        (16, 24, 16, 16),
        (16, 16, 16, 32),
        (32768, 32784, 128, 16),
        (65552, 16, 128, 16),
    ]:
        with pytest.raises(ValueError):
            ldlq_bytes(*bad)
    assert ldlq.fits(2048, 1536, 128, 16) and not ldlq.fits(32768, 32784, 128, 16)


def test_converter_selects_the_matrix_loop_only_when_enabled_and_within_limits(monkeypatch):
    from ponyexl3.convert import hessian
    from ponyexl3.ref.codebook import CodebookMode

    inner, factor = matrices()
    calls = []

    def whole(weight, l_factor, **options):
        calls.append(options)
        return np.zeros((2, 3, 64), np.uint16), weight.astype(np.float32) + np.float32(1)

    monkeypatch.setattr(ldlq, "converter_ldlq", whole)
    result = hessian.ldlq_inner_matrix(
        inner, factor, k=4, cb=CodebookMode.MCG, search_backend="native", collect_states=False
    )
    assert calls == [{"k": 4, "cb": CodebookMode.MCG, "buf_size_rows": 128, "feedback_rows": 16}]
    assert result.states is None and result.stats["native_ldlq_matrix"] is True
    assert result.stats["inner_mse"] == 1.0

    def refuse(*_, **__):
        raise AssertionError("the per-group loop must not call the matrix service")

    def stop(*_, **__):
        raise LookupError("per-group loop reached")

    monkeypatch.setattr(ldlq, "converter_ldlq", refuse)
    monkeypatch.setattr(hessian, "quantize_inner_matrix_direct", stop)
    for setup in [
        lambda: monkeypatch.setenv("MLXL3_NATIVE_LDLQ_MATRIX", "0"),
        lambda: (
            monkeypatch.delenv("MLXL3_NATIVE_LDLQ_MATRIX"),
            monkeypatch.setattr(ldlq, "fits", lambda *_: False),
        ),
    ]:
        setup()
        with pytest.raises(LookupError):
            hessian.ldlq_inner_matrix(
                inner,
                factor,
                k=4,
                cb=CodebookMode.MCG,
                search_backend="native",
                collect_states=False,
            )
    monkeypatch.undo()
    monkeypatch.setattr(ldlq, "converter_ldlq", refuse)
    monkeypatch.setattr(hessian, "quantize_inner_matrix_direct", stop)
    with pytest.raises(LookupError):
        hessian.ldlq_inner_matrix(
            inner, factor, k=4, cb=CodebookMode.MCG, search_backend="native", collect_states=True
        )


def test_engine_trellis_shaders_match_the_maintained_mlx_kernels():
    pytest.importorskip("mlx.core")
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_trellis_shaders

    generated = generate_trellis_shaders.sources()
    assert sorted(generated) == [2, 3, 4, 5, 6, 7, 8]
    for k, text in generated.items():
        assert (ROOT / f"native/shaders/quantize_tiles_k{k}.metal").read_text() == text
        assert text.count("MLXL3_QUANT_DECODE(") == 3 and "dq_cw" not in text
        assert ("sorted_values [[buffer(5)]]" in text) == (k >= 7)
    # Compact 8-bit backpointers exactly where the maintained kernels use them.
    assert [k for k, text in generated.items() if "device uchar* temp_edges" in text] == [
        2,
        3,
        5,
        6,
    ]
