"""Compare independently compressed matrix payloads from a trained MoE."""

import argparse
import io
import json
import re
import statistics
import struct
import time
import zlib
from pathlib import Path

import numpy as np
import zstandard as zstd
from PIL import Image


def png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG", compress_level=9)
    return stream.getvalue()


def pixels(payload):
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image)


def variants(raw, shape):
    planes = np.frombuffer(raw, dtype=np.uint8).reshape(*shape, 4)
    shuffled = planes.transpose(2, 0, 1).tobytes()

    def unshuffle(stream):
        return np.frombuffer(stream, dtype=np.uint8).reshape(4, *shape).transpose(1, 2, 0).tobytes()

    byte_png = tuple(png(plane) for plane in planes.transpose(2, 0, 1))
    gray = png(np.frombuffer(raw, dtype="<u2").reshape(shape[0], shape[1] * 2))
    yield "png-gray16", (gray,), lambda: pixels(gray).astype("<u2", copy=False).tobytes()
    yield "png-byte-planes", byte_png, lambda: np.stack(
        [pixels(p) for p in byte_png], axis=-1
    ).tobytes()
    for label, data in (("raw", raw), ("shuffle", shuffled)):
        deflate = zlib.compress(data, 9)
        zstandard = zstd.ZstdCompressor(level=9).compress(data)
        decoder = zstd.ZstdDecompressor()
        restore = bytes if label == "raw" else unshuffle
        yield f"deflate-{label}", (deflate,), lambda: restore(zlib.decompress(deflate))
        yield f"zstd-{label}", (zstandard,), lambda: restore(decoder.decompress(zstandard))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    blob = args.checkpoint.read_bytes()
    size = struct.unpack_from("<Q", blob)[0]
    header = json.loads(blob[8 : 8 + size])
    start = 8 + size
    totals = {}
    raw_bytes = matrices = 0
    for key, spec in header.items():
        if not re.fullmatch(r"model.decoder.layers.\d+.experts.(down_proj|gate_up_proj)", key):
            continue
        count, rows, cols = spec["shape"]
        assert spec["dtype"] == "F32"
        offset, end = spec["data_offsets"]
        stride = rows * cols * 4
        assert end - offset == count * stride
        for index in range(count):
            pos = start + offset + stride * index
            raw = blob[pos : pos + stride]
            raw_bytes += len(raw)
            matrices += 1
            for label, payloads, decode in variants(raw, (rows, cols)):
                assert decode() == raw, (key, index, label)
                times = []
                for _ in range(7):
                    before = time.perf_counter_ns()
                    decode()
                    times.append(time.perf_counter_ns() - before)
                total = totals.setdefault(label, {"bytes": 0, "sum_median_decode_ms": 0.0})
                total["bytes"] += sum(map(len, payloads))
                total["sum_median_decode_ms"] += statistics.median(times) / 1e6
    assert matrices
    print(json.dumps({"matrices": matrices, "raw_bytes": raw_bytes, "results": totals}, indent=2))


if __name__ == "__main__":
    main()
