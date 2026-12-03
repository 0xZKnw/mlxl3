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


# Resident double: same transport contract, one process for every request.
WORKER = """#!/usr/bin/env python3
import json,os,sys,time
from pathlib import Path
import numpy as np
assert sys.argv[1]=='ldlq-worker' and sys.argv[3]=='--max-scratch-bytes'
root=Path(sys.argv[2]);scratch=int(sys.argv[4]);fault=os.environ.get('LDLQ_FAULT','')
Path(os.environ['LDLQ_LOG']).open('a').write(f'start {os.getpid()}\\n')
for line in sys.stdin:
    f=line.split(' ');i=int(f[0]);rows,cols,k,cb,buf,fb=map(int,f[1:])
    Path(os.environ['LDLQ_LOG']).open('a').write(f'request {os.getpid()} {line}')
    if fault=='silent':time.sleep(30)
    if fault=='exit':sys.exit(3)
    if fault=='invalid':print('not JSON',flush=True);continue
    d=root/str(i);x=np.fromfile(d/'inner.f32','<f4');l=np.fromfile(d/'factor.f32','<f4')
    assert x.size==rows*cols and l.size==rows*rows
    words=rows//16*(cols//16)*16*k;out=d/'result';out.mkdir()
    (out/'reconstructed.f32').write_bytes(x.tobytes())
    (out/'packed.u16').write_bytes(((np.arange(words)+i)%65536).astype('<u2').tobytes())
    r={'schema':1,'status':'complete','rows':rows,'cols':cols,'k':k,'codebook':cb,'buf_rows':buf,'feedback_rows':fb,'max_scratch_bytes':scratch,'values':x.size,'packed_words':words,'arithmetic':'nax-tf32'}
    if fault=='foreign':r['cols']+=16
    if fault=='partial':(out/'packed.u16').write_bytes(b'')
    (out/'report.json').write_text(json.dumps(r))
    e={'id':i+(fault=='replay'),'report':r}
    if fault=='extra-key':e['path']='/'
    if fault=='two-lines':print(json.dumps(e))
    print(json.dumps(e),flush=True)
"""


@pytest.fixture
def resident(tmp_path, monkeypatch):
    path = tmp_path / "engine"
    path.write_text(WORKER.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
    path.chmod(0o755)
    log = tmp_path / "log"
    log.write_text("")
    monkeypatch.setenv("LDLQ_LOG", str(log))
    monkeypatch.setenv("MLXL3_NATIVE_ENGINE", str(path))
    monkeypatch.delenv("MLXL3_NATIVE_LDLQ_SERVICE", raising=False)
    ldlq.close_service()
    yield log
    ldlq.close_service()


def convert(inner, factor, k=4, cb=1):
    return ldlq.converter_ldlq(inner, factor, k=k, cb=cb, buf_size_rows=128, feedback_rows=16)


def test_one_resident_engine_serves_sequential_matrices_and_leaves_no_request_files(resident):
    inner, factor = matrices()
    first, echoed = convert(inner, factor)
    root = Path(ldlq._SERVICE[2].name)
    assert list(root.iterdir()) == []
    wide, wide_factor = matrices(48, 64)
    second, _ = convert(wide, wide_factor, k=3, cb=0)
    np.testing.assert_array_equal(echoed, inner)
    np.testing.assert_array_equal(first.ravel(), np.arange(384) + 1)
    np.testing.assert_array_equal(second.ravel(), np.arange(3 * 4 * 48) + 2)
    lines = resident.read_text().splitlines()
    assert [line.split()[0] for line in lines] == ["start", "request", "request"]
    assert len({line.split()[1] for line in lines}) == 1
    assert lines[1].split()[2:] == ["1", "32", "48", "4", "1", "128", "16"]
    assert lines[2].split()[2:] == ["2", "48", "64", "3", "0", "128", "16"]
    assert list(root.iterdir()) == []
    process = ldlq._SERVICE[1].process
    ldlq.close_service()
    assert process.poll() is not None and not root.exists() and ldlq._SERVICE is None


@pytest.mark.parametrize(
    "fault", ["exit", "invalid", "foreign", "partial", "replay", "extra-key", "two-lines"]
)
def test_a_failed_resident_engine_is_closed_and_never_reused(resident, monkeypatch, fault):
    inner, factor = matrices()
    convert(inner, factor)
    process, root = ldlq._SERVICE[1].process, Path(ldlq._SERVICE[2].name)
    monkeypatch.setenv("LDLQ_FAULT", fault)
    # The running double read its fault at launch: restart it under the fault.
    ldlq.close_service()
    assert process.poll() is not None and not root.exists()
    with pytest.raises(RuntimeError):
        convert(inner, factor)
    assert ldlq._SERVICE is None
    monkeypatch.delenv("LDLQ_FAULT")
    packed, _ = convert(inner, factor)
    np.testing.assert_array_equal(packed.ravel(), np.arange(384) + 1)
    assert [line.split()[0] for line in resident.read_text().splitlines()].count("start") == 3


def test_cancellation_and_deadline_kill_the_resident_engine(resident, monkeypatch):
    from ponyexl3.convert import cancel

    from mlxl3_quantizer.process import TileWorker

    inner, factor = matrices()
    monkeypatch.setenv("LDLQ_FAULT", "silent")
    flag = threading.Event()

    def stop():
        if flag.is_set():
            raise KeyboardInterrupt

    monkeypatch.setattr(cancel, "raise_if_requested", stop)
    threading.Timer(0.3, flag.set).start()
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        convert(inner, factor)
    assert ldlq._SERVICE is None and time.monotonic() - started < 10
    root = resident.parent / "root"
    root.mkdir()
    engine = resident.parent / "engine"
    with TileWorker([str(engine), "ldlq-worker", str(root), "--max-scratch-bytes", "1"]) as worker:
        with pytest.raises(TimeoutError):
            ldlq_matrix_native(
                inner, factor, 4, engine=engine, timeout=0.3, _service=(worker, root)
            )
        assert list(root.iterdir()) == []
    assert worker.process.poll() is not None


def test_service_flag_selects_one_process_per_matrix_or_fails_closed(resident, engine, monkeypatch):
    monkeypatch.setenv("MLXL3_NATIVE_ENGINE", str(engine))
    monkeypatch.setenv("MLXL3_NATIVE_LDLQ_SERVICE", "0")
    packed, _ = convert(*matrices())
    np.testing.assert_array_equal(packed.ravel(), np.arange(384))
    assert ldlq._SERVICE is None and resident.read_text() == ""
    monkeypatch.setenv("MLXL3_NATIVE_LDLQ_SERVICE", "yes")
    with pytest.raises(RuntimeError):
        convert(*matrices())
    monkeypatch.setenv("MLXL3_NATIVE_LDLQ_SERVICE", "1")
    monkeypatch.setenv("MLXL3_NATIVE_ENGINE", str(resident.parent / "missing"))
    with pytest.raises(RuntimeError):
        convert(*matrices())
    assert ldlq._SERVICE is None


def test_packed_trellis_shaders_are_current_and_keep_the_ported_arithmetic():
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_packed_trellis_shaders as packed

    for k, (width, bits) in packed.LAYOUT.items():
        text = packed.packed(k)
        assert (ROOT / f"native/shaders/quantize_tiles_packed_k{k}.metal").read_text() == text
        ported = (ROOT / f"native/shaders/quantize_tiles_k{k}.metal").read_text()
        # Same searches: every candidate update and cost store of the ported kernel survives.
        for line in ported.splitlines():
            if "select(pred" in line or "= min(best" in line or "half2(best" in line:
                assert line in text
        assert text.count("MLXL3_QUANT_DECODE(") == ported.count("MLXL3_QUANT_DECODE(")
        assert "uchar(128)" not in text and "ushort(best_pred)" not in text
        assert f"#define PACK_BITS {bits}u" in text and "tile_flags[tile]" in text
        assert text.count("if (pass == 1u || ri < 128u)") == 1
        assert text.count("saturated = true") == 1


def test_packed_trellis_generator_rejects_an_unexpected_ported_kernel(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_packed_trellis_shaders as packed

    source = (ROOT / "native/shaders/quantize_tiles_k2.metal").read_text()
    (tmp_path / "quantize_tiles_k2.metal").write_text(
        source.replace("fresh == 128u", "fresh == 129u")
    )
    monkeypatch.setattr(packed, "SHADERS", tmp_path)
    with pytest.raises(RuntimeError, match="traceback read"):
        packed.packed(2)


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
