"""Run frozen feedback or preassigned reporting schedules on the original V3 FIFO."""
import ctypes
import os
from pathlib import Path
import subprocess

import numpy as np
from numpy.ctypeslib import ndpointer

HERE = Path(__file__).resolve().parent
OUTPUT_DTYPES = {
    "state": "uint8", "time": "float64", "bytes": "int32", "backlog": "float64",
    "high": "uint8", "dispatches": "uint8", "polls": "uint8",
}


def compile_engine(tmpdir):
    """Build once per process in a caller-provided temporary directory."""
    lib = Path(tmpdir).resolve() / "v5_dispatch.so"
    subprocess.run([
        os.getenv("CXX", "g++"), "-O3", "-std=c++17", "-fPIC", "-shared",
        str(HERE / "fifo_dispatch.cpp"), "-o", str(lib),
    ], check=True)
    fn = ctypes.CDLL(str(lib)).simulate_dispatch
    fn.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_bool, ctypes.c_bool, ctypes.c_int, ctypes.c_double,
    ] + [ndpointer(dtype=d, flags="C_CONTIGUOUS") for d in
         ["float64", "int32", "float64", "uint8", "int32", "float64", "int32", "float64",
          *OUTPUT_DTYPES.values()]]
    fn.restype = ctypes.c_int
    return fn


def schedule(arm, blocks, D):
    """Decode the V3 arm names. The high branch operates at or above threshold."""
    if arm in blocks:
        return blocks[arm], None, 0.
    group, side, pct = arm.split("_")
    if group not in {"fixed", "greedy"} or side not in {"busy", "free"}:
        raise ValueError(f"Unknown queue-dependent arm {arm}")
    low, high = ("all", group) if side == "busy" else (group, "all")
    return blocks[low], blocks[high], D*int(pct)/100.


def _vector(values, n, dtype):
    return np.ascontiguousarray(np.broadcast_to(values, (n,)), dtype=dtype)


def replay(fn, trace, cut, D, low, high=None, threshold=0, command=None):
    """Return all arrivals including warmup; V3 state 1 is release and 0 is timeout.

    command=None is a genuinely local start. A tuple requests one reliable, in-band
    initial multicast per arrival, charging its admitted bytes and path delay. A
    zero-byte in-band multicast can still wait behind work already in the FIFO.
    """
    arrival = np.ascontiguousarray(trace["arrival"], dtype="float64")
    n = len(arrival)
    scores = np.ascontiguousarray(trace["scores"], dtype="int32")
    runtime = np.ascontiguousarray(trace["runtime"], dtype="float64")
    survives = np.ascontiguousarray(trace["uniform"] >= .02, dtype="uint8")
    if n == 0 or arrival.shape != (n,) or any(a.shape != (n,5) for a in (scores,runtime,survives)):
        raise ValueError("A trace must have five views per arrival")
    if not D > 0 or not threshold >= 0:
        raise ValueError("Invalid deadline or switch threshold")
    command_bytes, path_ms = (0,0.) if command is None else command
    if int(command_bytes) != command_bytes or command_bytes < 0 or not path_ms >= 0:
        raise ValueError("Invalid command serialization or path delay")

    low_mask = _vector(low[0], n, "int32")
    low_timer = _vector(low[1], n, "float64")
    high_mask = low_mask if high is None else _vector(high[0], n, "int32")
    high_timer = low_timer if high is None else _vector(high[1], n, "float64")
    if min(low_mask.min(), high_mask.min()) < 1 or max(low_mask.max(), high_mask.max()) > 31:
        raise ValueError("Invalid first-group mask")
    out = {key: np.zeros(n, dtype=dtype) for key,dtype in OUTPUT_DTYPES.items()}
    error = fn(n, int(cut), D, threshold, high is not None, command is not None,
               int(command_bytes), path_ms, arrival, scores, runtime, survives,
               low_mask, low_timer, high_mask, high_timer, *out.values())
    if error:
        raise RuntimeError(f"V3 FIFO invariant failed ({error})")
    out["staged"] = np.where(out["high"], high_mask, low_mask) != 31
    return out


def replay_mix(fn, trace, cut, D, blocks, group, stage, command=None):
    """Mix all-five and the product's group according to an externally assigned vector.

    Stage choices must be set independently of test labels and future arrivals for
    the backlog-blind experiment. The group masks may depend on the known product.
    """
    stage = np.asarray(stage)
    n = len(trace["arrival"])
    if stage.shape != (n,) or not np.all((stage==0)|(stage==1)):
        raise ValueError("One binary stage decision per arrival is required")
    mask, timer = blocks[group]
    all_mask, all_timer = blocks["all"]
    preassigned = (np.where(stage, mask, all_mask), np.where(stage, timer, all_timer))
    return replay(fn, trace, cut, D, preassigned, command=command)
