import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-tools"))
from ergo_convert import convert


class ConversionTest(unittest.TestCase):
    def test_preserves_dense_bytes_and_repacks_experts(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            codes = bytes([0x21] * 16 + [0x43] * 16)
            scales = bytes([127, 128])
            dense = bytes(range(8))
            tensors = {
                "layers.1.feed_forward.up_proj": ("U8", [2, 1, 16], codes),
                "layers.1.feed_forward.up_proj_scale": ("U8", [2, 1, 1], scales),
                "norm.weight": ("F32", [2], dense),
            }
            header = {}
            payload = bytearray()
            for name, (dtype, shape, data) in tensors.items():
                header[name] = dict(dtype=dtype, shape=shape,
                                    data_offsets=[len(payload), len(payload) + len(data)])
                payload.extend(data)
            raw = json.dumps(header).encode()
            (root / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
            (root / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": dict.fromkeys(tensors, "model.safetensors")}))
            (root / "config.json").write_text('{"model_type":"ergo"}')
            output = root / "ergo.gguf"
            convert(root, output)
            result = output.read_bytes()
            self.assertEqual(result[:4], b"GGUF")
            self.assertEqual(struct.unpack_from("<Q", result, 8)[0], 2)
            packed = bytes([127] + [0x11, 0x22] * 8 + [128] + [0x33, 0x44] * 8)
            self.assertEqual(result[-96:-62], packed)
            self.assertEqual(result[-32:-24], dense)
            with self.assertRaises(FileExistsError):
                convert(root, output)


if __name__ == "__main__":
    unittest.main()
