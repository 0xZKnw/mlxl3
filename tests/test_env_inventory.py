"""docs/env-variables.md lists every MLXL3_* variable the engine reads, and stays current."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("env_inventory", ROOT / "scripts/env_inventory.py")
env_inventory = importlib.util.module_from_spec(spec)
sys.modules["env_inventory"] = env_inventory  # dataclasses look the module up
spec.loader.exec_module(env_inventory)


def test_the_committed_inventory_is_current():
    assert env_inventory.main(["--check"]) == 0


def test_production_and_test_reads_are_told_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(env_inventory, "ROOT", tmp_path)
    source = tmp_path / "native/src/feature.rs"
    source.parent.mkdir(parents=True)
    source.write_text(
        'fn on() -> bool { std::env::var("MLXL3_LIVE").is_ok() }\n'
        "#[cfg(test)]\nmod tests {\n"
        '    fn t() { std::env::var("MLXL3_ONLY_TEST").ok(); std::env::var("MLXL3_LIVE").ok(); }\n}\n'
    )
    helper = tmp_path / "native/tests/gpu.rs"
    helper.parent.mkdir(parents=True)
    helper.write_text('const MODEL: &str = "MLXL3_GPU_MODEL";\n')
    ffi = tmp_path / "native/ffi/bridge.cpp"
    ffi.parent.mkdir(parents=True)
    ffi.write_text('auto v = getenv("MLXL3_FFI");\n')
    found = env_inventory.collect(sorted([source, helper, ffi]))
    assert found["MLXL3_LIVE"].production == ["native/src/feature.rs:1"]
    assert found["MLXL3_LIVE"].tests == ["native/src/feature.rs:4"]
    assert found["MLXL3_ONLY_TEST"].production == []
    assert found["MLXL3_GPU_MODEL"].production == []
    assert found["MLXL3_FFI"].production == ["native/ffi/bridge.cpp:1"]
    text = env_inventory.render(found, ["MLXL3_LIVE"])
    production, tests = text.split("## Read only by tests")
    assert "`MLXL3_LIVE` (set by the apps)" in production and "MLXL3_ONLY_TEST" in tests
    assert "MLXL3_FFI" in production and "MLXL3_GPU_MODEL" in tests


def test_a_new_variable_makes_the_check_fail(tmp_path, monkeypatch):
    stale = tmp_path / "env-variables.md"
    stale.write_text(
        (ROOT / "docs/env-variables.md").read_text(encoding="utf-8").replace("MLXL3_", "MLXL4_", 1)
    )
    monkeypatch.setattr(env_inventory, "OUTPUT", stale)
    monkeypatch.setattr(env_inventory, "ROOT", ROOT)
    assert env_inventory.main(["--check"]) == 1


def test_the_app_set_list_is_read_from_the_engine():
    names = env_inventory.app_set()
    assert "MLXL3_NATIVE_QWEN_PROFILE" in names and "MLXL3_OWNER_PID" in names
