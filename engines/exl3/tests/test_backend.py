import json
import tempfile
import unittest
from pathlib import Path

from mlxl3_exl3.backend import (DEFAULT_CONTEXT, MAX_CONTEXT, MAX_IMAGE_PIXELS, PAGE_SIZE,
                                BackendError, FakeBackend, is_exl3_checkpoint, new_token_budget,
                                open_image, resolve_context)
from mlxl3_exl3.protocol import parse_request


def _png(width: int, height: int, rows: bytes | None = None) -> bytes:
    """A grayscale PNG; its pixels are zero rows unless `rows` (raw scanlines) is given."""
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw = rows if rows is not None else bytes(width + 1) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


try:
    import PIL  # noqa: F401
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


@unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
class ImageTests(unittest.TestCase):
    def test_small_pictures_open_as_rgb(self):
        image = open_image(_png(3, 2, bytes([0, 1, 2, 3]) * 2))
        self.assertEqual((image.mode, image.size), ("RGB", (3, 2)))

    def test_an_oversized_picture_is_refused_before_decoding(self):
        # 9000x9000 = 81 Mpx: under Pillow's own 89 Mpx warning, ~79 KiB of PNG, 81 MiB decoded.
        bomb = _png(9000, 9000)
        self.assertLess(len(bomb), 200_000)
        self.assertGreater(9000 * 9000, MAX_IMAGE_PIXELS)
        with self.assertRaises(BackendError) as caught:
            open_image(bomb)
        self.assertIn("9000x9000", str(caught.exception))
        # The limit itself is accepted on the header (the zero pixels are not decoded here).
        side = int(MAX_IMAGE_PIXELS ** 0.5)
        from PIL import Image
        import io
        self.assertLessEqual(side * side, MAX_IMAGE_PIXELS)
        self.assertEqual(Image.open(io.BytesIO(_png(side, 1))).size, (side, 1))

    def test_other_formats_and_damaged_pictures_are_refused(self):
        import io
        from PIL import Image
        gif = io.BytesIO()
        Image.new("L", (2, 2)).save(gif, format="GIF")
        tiff = io.BytesIO()
        Image.new("L", (2, 2)).save(tiff, format="TIFF")
        noisy = _png(64, 64, b"".join(b"\0" + bytes((x * 31 + y * 17) % 251 for x in range(64)) for y in range(64)))
        for data in (gif.getvalue(), tiff.getvalue(), b"", b"\x89PNG\r\n\x1a\n", noisy[: len(noisy) // 2]):
            with self.subTest(data=data[:12]):
                with self.assertRaises(BackendError):
                    open_image(data)


class ContextTests(unittest.TestCase):
    def test_automatic_context(self):
        self.assertEqual(resolve_context(0, 131072), DEFAULT_CONTEXT)
        self.assertEqual(resolve_context(0, 4096), 4096)
        self.assertEqual(resolve_context(0, 1000), 1024)  # whole pages
        self.assertEqual(resolve_context(0, 10), PAGE_SIZE)

    def test_explicit_context_rounds_up_to_pages(self):
        self.assertEqual(resolve_context(1, 8192), PAGE_SIZE)
        self.assertEqual(resolve_context(257, 8192), 512)
        self.assertEqual(resolve_context(8192, 8192), 8192)
        self.assertEqual(resolve_context(MAX_CONTEXT, 10 * MAX_CONTEXT), MAX_CONTEXT)

    def test_exhaustive_small_domain(self):
        # Every requested size up to 4 pages against several limits: result is a
        # whole number of pages, covers the request, and exceeds it by < 1 page.
        for limit in (PAGE_SIZE, 3 * PAGE_SIZE + 7, 4 * PAGE_SIZE):
            for requested in range(1, limit + 1):
                value = resolve_context(requested, limit)
                self.assertEqual(value % PAGE_SIZE, 0)
                self.assertGreaterEqual(value, requested)
                self.assertLess(value - requested, PAGE_SIZE)

    def test_invalid_context(self):
        with self.assertRaises(BackendError):
            resolve_context(-1, 4096)
        with self.assertRaises(BackendError):
            resolve_context(4097, 4096)
        with self.assertRaises(BackendError):
            resolve_context(MAX_CONTEXT + 1, 10 * MAX_CONTEXT)

    def test_token_budget(self):
        self.assertEqual(new_token_budget(-1, 100, 1024), 924)
        self.assertEqual(new_token_budget(10, 100, 1024), 10)
        self.assertEqual(new_token_budget(5000, 100, 1024), 924)
        for prompt in (1024, 2000):
            with self.assertRaises(BackendError):
                new_token_budget(-1, prompt, 1024)


class CheckpointTests(unittest.TestCase):
    def check(self, payload):
        with tempfile.TemporaryDirectory() as folder:
            if payload is not None:
                Path(folder, "config.json").write_text(payload, encoding="utf-8")
            return is_exl3_checkpoint(folder)

    def test_detection(self):
        self.assertTrue(self.check(json.dumps({"quantization_config": {"quant_method": "EXL3"}})))
        self.assertFalse(self.check(json.dumps({"quantization_config": {"quant_method": "gptq"}})))
        self.assertFalse(self.check(json.dumps({"quantization_config": "exl3"})))
        self.assertFalse(self.check("{"))
        self.assertFalse(self.check(None))


class FakeBackendTests(unittest.TestCase):
    def test_budget_truncates(self):
        backend = FakeBackend("unused", 0)
        request = parse_request(json.dumps({"type": "generate", "request_id": "r", "max_tokens": 2,
                                            "messages": [{"role": "user", "content": "a b c"}]}))
        items = list(backend.generate(request, lambda: False))
        self.assertEqual([i["text"] for i in items if "text" in i], ["a", " b"])
        self.assertEqual(items[-1]["stats"]["stop_reason"], "max_new_tokens")


if __name__ == "__main__":
    unittest.main()
