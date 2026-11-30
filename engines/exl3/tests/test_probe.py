import unittest

from mlxl3_exl3.probe import in_wsl, no_gpu_hints, wsl_report


class ProbeTests(unittest.TestCase):
    def test_wsl_detection(self):
        self.assertTrue(in_wsl("Linux version 6.6.87.2-microsoft-standard-WSL2 (root@host)"))
        self.assertTrue(in_wsl("Linux version 4.4.0-19041-Microsoft"))
        self.assertFalse(in_wsl("Linux version 6.8.0-45-generic (buildd@lcy02)"))

    def test_wsl_report_reads_paths_and_env(self):
        present = {"/dev/dxg", "/usr/lib/wsl/lib/libdxcore.so", "/opt/rocm/lib/librocdxg.so"}
        report = wsl_report(exists=present.__contains__, environ={"HSA_ENABLE_DXG_DETECTION": "1"})
        self.assertEqual(report, {"dxg_device": True, "dxcore": True,
                                  "rocdxg": "/opt/rocm/lib/librocdxg.so", "dxg_detection": True})
        empty = wsl_report(exists=lambda _: False, environ={})
        self.assertEqual(empty, {"dxg_device": False, "dxcore": False, "rocdxg": None, "dxg_detection": False})

    def test_hints_name_each_missing_piece(self):
        missing = no_gpu_hints("rocm", {"dxg_device": False, "dxcore": False, "rocdxg": None, "dxg_detection": False})
        text = "\n".join(missing)
        for needle in ("/dev/dxg", "libdxcore", "librocdxg", "HSA_ENABLE_DXG_DETECTION", "Adrenalin", "RX 6000"):
            self.assertIn(needle, text)
        complete = no_gpu_hints("rocm", {"dxg_device": True, "dxcore": True, "rocdxg": "/x", "dxg_detection": True})
        self.assertEqual(len(complete), 2, "only driver and GPU support remain")
        self.assertIn("nvidia-smi", "\n".join(no_gpu_hints("cuda", None)))
        self.assertIn("reinstall", no_gpu_hints("cpu", None)[0])


class FakeTorch:
    """Just what probe() and Exl3Backend read before touching a model."""

    def __init__(self, capabilities, hip=None):
        import types
        self.__version__ = "2.10.0+fake"
        self.version = types.SimpleNamespace(cuda=None if hip else "12.8", hip=hip)
        caps = list(capabilities)
        props = [types.SimpleNamespace(name=f"GPU {i}", total_memory=8 << 30, major=a, minor=b)
                 for i, (a, b) in enumerate(caps)]
        self.cuda = types.SimpleNamespace(
            is_available=lambda: bool(caps), device_count=lambda: len(caps),
            get_device_properties=lambda i: props[i], get_device_capability=lambda i: caps[i])


class CudaCapabilityTests(unittest.TestCase):
    def run_probe(self, capabilities, hip=None):
        import sys
        import types
        from unittest import mock
        from mlxl3_exl3 import probe as probe_module
        exl3 = types.ModuleType("exllamav3")
        version = types.ModuleType("exllamav3.version")
        version.__version__ = "1.6.7"
        modules = {"torch": FakeTorch(capabilities, hip), "exllamav3": exl3, "exllamav3.version": version,
                   "triton": types.ModuleType("triton")}
        with mock.patch.dict(sys.modules, modules):
            return probe_module.probe()

    def test_boundary(self):
        from mlxl3_exl3.probe import MIN_CUDA_CAPABILITY, cuda_capability_error
        self.assertEqual(MIN_CUDA_CAPABILITY, (7, 5))
        for supported in [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (13, 1)]:
            self.assertIsNone(cuda_capability_error(supported), supported)
        for old in [(3, 5), (5, 2), (6, 0), (6, 1), (7, 0), (7, 2)]:
            message = cuda_capability_error(old)
            self.assertIn(f"{old[0]}.{old[1]}", message)
            self.assertIn("7.5", message)

    def test_probe_rejects_pascal_and_names_the_capability(self):
        report = self.run_probe([(6, 1)])
        self.assertFalse(report["ok"])
        self.assertIn("6.1", report["error"])
        self.assertEqual(report["devices"][0]["capability"], [6, 1])
        self.assertTrue(report["hints"])
        self.assertNotIn("exllamav3_version", report, "rejected before the engine import")

    def test_probe_accepts_turing_and_newer(self):
        for capability in [(7, 5), (8, 6), (12, 0)]:
            report = self.run_probe([capability])
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["exllamav3_version"], "1.6.7")

    def test_probe_judges_device_zero_the_worker_loads_on(self):
        self.assertTrue(self.run_probe([(8, 9), (6, 1)])["ok"])
        self.assertFalse(self.run_probe([(6, 1), (8, 9)])["ok"])

    def test_rocm_devices_are_not_judged_by_cuda_capability(self):
        report = self.run_probe([(6, 1)], hip="7.0")
        self.assertTrue(report["ok"], report)
        self.assertNotIn("capability", report["devices"][0])

    def test_backend_refuses_an_old_gpu_before_loading(self):
        import sys
        import tempfile
        import types
        from pathlib import Path
        from unittest import mock
        from mlxl3_exl3.backend import BackendError, Exl3Backend
        exl3 = types.ModuleType("exllamav3")
        for name in ("Cache", "Config", "Generator", "Model", "Tokenizer"):
            setattr(exl3, name, object)
        version = types.ModuleType("exllamav3.version")
        version.__version__ = "1.6.7"
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "config.json").write_text('{"quantization_config":{"quant_method":"exl3"}}')
            for capability, refused in [((6, 1), True), ((7, 5), False)]:
                modules = {"torch": FakeTorch([capability]), "exllamav3": exl3, "exllamav3.version": version}
                with mock.patch.dict(sys.modules, modules), self.assertRaises(Exception) as caught:
                    Exl3Backend(folder, 0)
                is_capability = isinstance(caught.exception, BackendError) and "compute capability" in str(caught.exception)
                self.assertEqual(is_capability, refused, caught.exception)
