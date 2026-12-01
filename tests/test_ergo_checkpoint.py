import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "config.json").write_text('{"model_type":"ergo"}')
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in ("norm.weight", "up", "up_scale")}
    }))
    header = json.dumps({
        "norm.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "up": {"dtype": "U8", "shape": [2, 1, 16], "data_offsets": [8, 40]},
        "up_scale": {"dtype": "U8", "shape": [2, 1, 1], "data_offsets": [40, 42]}
    }).encode()
    path = root / "model.safetensors"
    prefix = struct.pack("<Q", len(header)) + header
    path.write_bytes(prefix + b"12345678" + bytes([0x21] * 16 + [0x43] * 16 + [127, 129]))
    cli = subprocess.run([sys.argv[2], "-m", tmp, "--inspect"],
                         capture_output=True, text=True)
    assert cli.returncode != 0 and "Ergo: incompatible config field " in cli.stderr, cli
    subprocess.run([sys.argv[1], tmp], check=True)
    path.write_bytes(prefix + b"1234")
    broken = subprocess.run([sys.argv[1], tmp], capture_output=True, text=True)
    assert broken.returncode == 1 and "invalid tensor norm.weight" in broken.stderr, broken
    path.unlink()
    missing = subprocess.run([sys.argv[1], tmp], capture_output=True, text=True)
    assert missing.returncode == 1 and "cannot open shard" in missing.stderr, missing
    cli = subprocess.run([sys.argv[2], "-m", tmp, "--inspect"],
                         capture_output=True, text=True)
    assert cli.returncode != 0 and "Ergo: cannot open shard" in cli.stderr, cli
