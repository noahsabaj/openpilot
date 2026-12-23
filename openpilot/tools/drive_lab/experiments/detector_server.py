"""One GPU detector per machine, shared by every forked worker over a local socket.

The network, weights and pre/post-processing are those of the CPU path. Requests that
arrive while the GPU is busy run together as one batch, in half precision. Scores move
by about a thousandth, so results are validated by outcome and not bit for bit. Run it
as a script to serve; workers use `Remote` in place of an ONNX Runtime session.

A score is objectness times class probability, so a cell whose objectness is under
FLOOR can never reach a threshold above FLOOR. The GPU returns only the CELLS most
object-like cells. The rest read as zeros, which every such threshold rejects. If even
the last cell returned could matter, the call fails rather than dropping a detection.
"""

from __future__ import annotations

import argparse
import os
import queue
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

SHAPE_IN, SHAPE_OUT = (1, 3, 640, 640), (1, 8400, 85)
SIZE_IN = int(np.prod(SHAPE_IN))
FLOOR = 0.05
CELLS = 400
BATCH = 16
CACHE = Path.home() / ".cache/autopilot-detector"


def _read(conn, size):
    data = bytearray(size)
    view, got = memoryview(data), 0
    while got < size:
        n = conn.recv_into(view[got:])
        if not n:
            raise EOFError
        got += n
    return data


class Remote:
    """Drop-in for the detector's session. Connects on first use, so it can be created before a fork."""

    def __init__(self, path):
        self.path, self.conn, self.owner = str(path), None, None

    def run(self, outputs, feeds):
        x = feeds["images"]
        if outputs != ["output"] or x.shape != SHAPE_IN:
            raise ValueError("unexpected detector call")
        pixels = x.astype(np.uint8)
        if not np.array_equal(pixels, x):
            raise ValueError("detector input is not an 8-bit image")
        return [self.pixels(pixels)]

    def pixels(self, pixels):
        """Raw network output for one 8-bit image, as (1, 8400, 85)."""
        if self.owner != os.getpid():
            self.conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.conn.connect(self.path)
            self.owner = os.getpid()
        self.conn.sendall(memoryview(np.ascontiguousarray(pixels)).cast("B"))
        count = struct.unpack("<i", _read(self.conn, 4))[0]
        if count < 0:
            raise RuntimeError("detector returned invalid numbers or too many candidates")
        out = np.zeros(SHAPE_OUT, np.float32)
        if count:
            cells = np.frombuffer(_read(self.conn, 4 * count), np.int32)
            out[0, cells] = np.frombuffer(_read(self.conn, 4 * count * SHAPE_OUT[2]), np.float32).reshape(count, SHAPE_OUT[2])
        return out


def pack(cells, rows):
    """One image's most object-like cells as a reply: count, cell numbers, values."""
    if not np.isfinite(rows).all() or rows[:, 4].min() >= FLOOR:
        return struct.pack("<i", -1)
    keep = rows[:, 4] >= FLOOR
    return struct.pack("<i", int(keep.sum())) + cells[keep].astype(np.int32).tobytes() + rows[keep].astype(np.float32).tobytes()


def derive(weights, out):
    """The same network with a free batch size and 8-bit input, returning only its CELLS best cells."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(weights))
    graph = model.graph
    shapes = {i for n in graph.node if n.op_type == "Reshape" for i in n.input[1:]}
    changed = 0
    for tensor in [i for i in graph.initializer if i.name in shapes]:
        value = numpy_helper.to_array(tensor).copy()
        value[0] = 0  # keep the incoming batch size
        tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))
        changed += 1
    for node in graph.node:
        if node.op_type == "Constant" and node.output[0] in shapes:
            value = numpy_helper.to_array(node.attribute[0].t).copy()
            value[0] = 0
            node.attribute[0].t.CopyFrom(numpy_helper.from_array(value))
            changed += 1
    if changed != len(shapes) or not shapes:
        raise ValueError("unexpected detector graph")
    name, last = graph.input[0].name, graph.output[0].name
    for node in graph.node:
        node.input[:] = ["pixels" if i == name else i for i in node.input]
        node.output[:] = ["all_cells" if o == last else o for o in node.output]
    graph.node.insert(0, helper.make_node("Cast", [name], ["pixels"], to=TensorProto.FLOAT))
    for key, value in (("score_column", 4), ("cell_count", [CELLS])):
        graph.initializer.append(numpy_helper.from_array(np.array(value, np.int64), key))
    graph.node.extend(
        [
            helper.make_node("Gather", ["all_cells", "score_column"], ["objectness"], axis=2),
            helper.make_node("TopK", ["objectness", "cell_count"], ["best", "cells"], axis=1),
            helper.make_node("GatherND", ["all_cells", "pairs"], ["rows"], batch_dims=1),
        ]
    )
    graph.initializer.append(numpy_helper.from_array(np.array([2], np.int64), "last_axis"))
    # Opset 11 takes Unsqueeze axes as an attribute.
    graph.node.insert(len(graph.node) - 1, helper.make_node("Unsqueeze", ["cells"], ["pairs"], axes=[2]))
    del graph.initializer[-1]
    del graph.value_info[:]
    graph.input[0].type.tensor_type.elem_type = TensorProto.UINT8
    graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("cells", TensorProto.INT64, ["batch", CELLS]))
    graph.output.append(helper.make_tensor_value_info("rows", TensorProto.FLOAT, ["batch", CELLS, 85]))
    model.opset_import[0].version = max(12, model.opset_import[0].version)  # batched GatherND
    onnx.checker.check_model(model)
    onnx.save(model, str(out))


def session(path):
    """TensorRT in half precision when its libraries are present, else CUDA. Never falls back to the CPU."""
    import ctypes

    import onnxruntime as ort

    ort.preload_dlls()
    options = ort.SessionOptions()
    options.log_severity_level = 3
    libraries = Path(ort.__file__).parents[1] / "tensorrt_libs"
    providers = []
    if (libraries / "libnvinfer.so.10").exists():
        for name in ("libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"):
            ctypes.CDLL(str(libraries / name), mode=ctypes.RTLD_GLOBAL)
        CACHE.mkdir(parents=True, exist_ok=True)
        engine = {"trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(CACHE)}
        providers.append(("TensorrtExecutionProvider", engine))
    providers.append(("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}))
    made = ort.InferenceSession(str(path), options, providers=providers)
    if made.get_providers()[0] == "CPUExecutionProvider":
        raise RuntimeError("no GPU detector")
    return made


def serve(weights, path):
    derived = Path(path).with_suffix(".onnx")
    derive(weights, derived)
    net = session(derived)
    for n in (BATCH, 1, 2, 4, 8, BATCH):  # largest first: the compiled engine must cover every batch size
        net.run(["cells", "rows"], {"images": np.zeros((n, *SHAPE_IN[1:]), np.uint8)})
    waiting = queue.SimpleQueue()

    def infer():
        calls = images = 0
        busy = 0.0
        while True:
            jobs = [waiting.get()]
            while len(jobs) < BATCH and not waiting.empty():
                jobs.append(waiting.get())
            start = time.perf_counter()
            batch = jobs[0][0] if len(jobs) == 1 else np.concatenate([x for x, _ in jobs])
            cells, rows = net.run(["cells", "rows"], {"images": batch})
            busy += time.perf_counter() - start
            for i, (_, reply) in enumerate(jobs):
                reply.put((cells[i], rows[i]))
            calls, images = calls + 1, images + len(jobs)
            if images // 2000 != (images - len(jobs)) // 2000:
                print("served", images, "images,", round(images / calls, 1), "per batch,", round(1000 * busy / images, 2), "ms each", flush=True)

    def client(conn):
        reply = queue.SimpleQueue()
        with conn:
            try:
                while True:
                    waiting.put((np.frombuffer(_read(conn, SIZE_IN), np.uint8).reshape(SHAPE_IN), reply))
                    conn.sendall(pack(*reply.get()))
            except (EOFError, ConnectionResetError, BrokenPipeError):
                return

    threading.Thread(target=infer, daemon=True).start()
    Path(path).unlink(missing_ok=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(path))
        server.listen(128)
        print("detector ready", net.get_providers()[0], flush=True)
        while True:
            conn, _ = server.accept()
            threading.Thread(target=client, args=(conn,), daemon=True).start()


def stop(error):
    """End the process. If only its inference thread stopped, every worker would wait for a reply that never comes."""
    threading.__excepthook__(error)
    sys.stderr.flush()
    os._exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("path", type=Path)
    a = parser.parse_args()
    threading.excepthook = stop
    serve(a.weights, a.path)


if __name__ == "__main__":
    main()
