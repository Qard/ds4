"""Convert a local Amazon Ergo MXFP4 snapshot to GGUF with bounded memory."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import tempfile

from ergo_probe import pack_mxfp4


@dataclass(frozen=True)
class Tensor:
    file: object
    dtype: str
    shape: tuple
    offset: int
    size: int

    def read(self, offset, size):
        data = os.pread(self.file.fileno(), size, self.offset + offset)
        if len(data) != size:
            raise ValueError("checkpoint tensor was truncated during conversion")
        return data


def align(size):
    return (size + 31) & ~31


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def read_index(root, stack):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    tensors = {}
    for name, shard in index.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid shard filename: {shard}")
        if shard not in shards:
            file = stack.enter_context((root / shard).open("rb"))
            length, = struct.unpack("<Q", file.read(8))
            if length > 16 * 1024 * 1024:
                raise ValueError(f"oversized tensor directory: {shard}")
            shards[shard] = (file, 8 + length, json.loads(file.read(length)),
                             os.fstat(file.fileno()).st_size)
        file, base, directory, end = shards[shard]
        info = directory[name]
        start, stop = info["data_offsets"]
        shape = tuple(info["shape"])
        dtype = info["dtype"]
        width = {"U8": 1, "BF16": 2, "F32": 4}.get(dtype)
        if (not width or not shape or any(dim <= 0 for dim in shape)
                or not 0 <= start <= stop <= end - base
                or math.prod(shape) * width != stop - start):
            raise ValueError(f"invalid tensor extent or type: {name}")
        tensors[name] = Tensor(file, dtype, shape, base + start, stop - start)
    return tensors


def convert(root, output):
    if output.exists():
        raise FileExistsError(output)
    config = (root / "config.json").read_text()
    if json.loads(config).get("model_type") != "ergo":
        raise ValueError("expected an Ergo checkpoint")
    metadata = {"general.architecture": "ergo", "ergo.source_config": config}
    for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = root / filename
        if path.is_file():
            metadata["ergo." + filename] = path.read_text()

    with ExitStack() as stack:
        tensors = read_index(root, stack)
        specs = []
        position = 0
        consumed_scales = set()
        for name, tensor in tensors.items():
            if tensor.dtype == "U8" and name.endswith("_scale"):
                continue
            shape, size = tensor.shape, tensor.size
            scale = None
            if tensor.dtype == "U8":
                scale = tensors.get(name + "_scale")
                if (not scale or scale.dtype != "U8" or shape[-1] % 16
                        or scale.shape != (*shape[:-1], shape[-1] // 16)):
                    raise ValueError(f"invalid MXFP4 scales: {name}")
                consumed_scales.add(name + "_scale")
                shape = (*shape[:-1], shape[-1] * 2)
                size += scale.size
                kind = 39
            else:
                kind = {"F32": 0, "BF16": 30}[tensor.dtype]
            specs.append((name, tensor, scale, shape, size, kind, position))
            position += align(size)
        if consumed_scales != {name for name, t in tensors.items()
                               if t.dtype == "U8" and name.endswith("_scale")}:
            raise ValueError("checkpoint contains orphaned MXFP4 scales")

        # Publish only a complete output and never overwrite an existing pack.
        with tempfile.TemporaryDirectory(prefix=".ergo-", dir=output.parent) as temporary:
            path = Path(temporary) / "model.gguf"
            with path.open("wb") as fp:
                fp.write(b"GGUF" + struct.pack("<IQQ", 3, len(specs), len(metadata)))
                for key, value in metadata.items():
                    fp.write(string(key) + struct.pack("<I", 8) + string(value))
                for name, _, _, shape, _, kind, offset in specs:
                    fp.write(string(name) + struct.pack("<I", len(shape)))
                    fp.write(struct.pack("<" + "Q" * len(shape), *reversed(shape)))
                    fp.write(struct.pack("<IQ", kind, offset))
                fp.write(bytes(align(fp.tell()) - fp.tell()))
                for _, tensor, scale, _, size, _, _ in specs:
                    for offset in range(0, tensor.size, 1024 * 1024):
                        count = min(1024 * 1024, tensor.size - offset)
                        data = tensor.read(offset, count)
                        if scale:
                            data = pack_mxfp4(data, scale.read(offset // 16, count // 16))
                        fp.write(data)
                    fp.write(bytes(align(size) - size))
                fp.flush()
                os.fsync(fp.fileno())
            os.link(path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    convert(arguments.snapshot, arguments.output)
