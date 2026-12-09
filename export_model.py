"""
export_model.py -- put one of your models into the board sketch.

    python export_model.py model_float.npz
    python export_model.py model_ptq8.npz

Writes doorbell_gesture/model.h. Then open doorbell_gesture/doorbell_gesture.ino and upload.

The .npz must hold (the notebook's save_float() and save_int() write exactly this):
  every model:   kind ("float" or "int8"), name, mu (6,), sd (6,)
  float model:   W0 b0 W1 b1 W2 b2 ...        float32, W shaped (out, in) as in PyTorch
  int8 model:    bits, and for every layer i:
                   Wq{i}       int8  (out, in)   values within +-(2**(bits-1) - 1)
                   bq{i}       int32 (out,)      bias in units of in_scale{i} * w_scale{i}
                   w_scale{i}  float             weight scale
                   in_scale{i} float             scale of the 8-bit activations coming INTO layer i
"""
import argparse
import os

import numpy as np

CLASSES = ["idle", "wave", "circle", "shake", "knock", "tilt"]
WINDOW, CH = 100, 6


def fail(msg):
    raise SystemExit(f"export_model.py: {msg}")


def arr(name, a, ctype, per_line=16):
    flat = a.ravel()
    fmt = (lambda v: f"{v:.9g}f") if ctype == "float" else str
    body = ",\n  ".join(", ".join(fmt(v) for v in flat[i:i + per_line]) for i in range(0, len(flat), per_line))
    return f"alignas(16) static const {ctype} {name}[{len(flat)}] = {{\n  {body}\n}};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="the .npz your notebook saved")
    ap.add_argument("--out", default=os.path.join("doorbell_gesture", "model.h"))
    a = ap.parse_args()
    d = np.load(a.model, allow_pickle=False)
    for k in ("kind", "name", "mu", "sd"):
        if k not in d: fail(f"{a.model} has no '{k}'. Save it with the notebook's save_float() or save_int().")
    kind, name = str(d["kind"]), str(d["name"])
    mu, sd = d["mu"].astype(np.float32).ravel(), d["sd"].astype(np.float32).ravel()
    if mu.size != CH or sd.size != CH: fail(f"mu and sd must have {CH} values (one per channel)")
    if kind not in ("float", "int8"): fail("kind must be 'float' or 'int8'")
    pre = "W" if kind == "float" else "Wq"
    n = 0
    while f"{pre}{n}" in d: n += 1
    if n == 0: fail(f"no {pre}0 in the file")
    Ws = [d[f"{pre}{i}"] for i in range(n)]
    sizes = [Ws[0].shape[1]] + [W.shape[0] for W in Ws]
    for i, W in enumerate(Ws):
        if W.ndim != 2: fail(f"{pre}{i} must be 2-D (out, in)")
        if i and W.shape[1] != Ws[i - 1].shape[0]: fail(f"{pre}{i} takes {W.shape[1]} inputs but layer {i-1} gives {Ws[i-1].shape[0]}")
    if sizes[0] != WINDOW * CH: fail(f"the first layer must take {WINDOW} x {CH} = {WINDOW * CH} inputs, not {sizes[0]}")
    if sizes[-1] != len(CLASSES): fail(f"the last layer must give {len(CLASSES)} outputs, not {sizes[-1]}")
    if max(sizes) > 1024: fail("no layer may be wider than 1024")

    h = [f"// model.h -- written by export_model.py from {os.path.basename(a.model)}. Do not edit; export again.",
         "#pragma once", "#include <stdint.h>",
         f'#define MODEL_NAME "{name}"', f"#define MODEL_INT8 {int(kind == 'int8')}",
         f"#define MODEL_BITS {int(d['bits']) if kind == 'int8' else 32}",
         f'#define MODEL_CLASSES "{",".join(CLASSES)}"', f"#define MODEL_NUM_CLASSES {len(CLASSES)}",
         f"#define MODEL_WINDOW {WINDOW}", f"#define MODEL_CH {CH}",
         f"static const int MLP_N_LAYERS = {n};",
         f"static const int MLP_SIZES[{n + 1}] = {{{', '.join(map(str, sizes))}}};",
         arr("NORM_MU", mu, "float"), arr("NORM_SD", sd, "float")]
    if kind == "float":
        for i in range(n):
            h += [arr(f"LAYER{i}_W", d[f"W{i}"].astype(np.float32), "float"), arr(f"LAYER{i}_B", d[f"b{i}"].astype(np.float32), "float")]
        h += [f"static const float *const MLP_W[{n}] = {{{', '.join(f'LAYER{i}_W' for i in range(n))}}};",
              f"static const float *const MLP_B[{n}] = {{{', '.join(f'LAYER{i}_B' for i in range(n))}}};"]
        summary = "float32"
    else:
        bits = int(d["bits"])
        if not 2 <= bits <= 8: fail("bits must be 2 to 8")
        qmax = 2 ** (bits - 1) - 1
        req = []
        for i in range(n):
            for k in (f"bq{i}", f"w_scale{i}", f"in_scale{i}"):
                if k not in d: fail(f"no '{k}' in the file")
            W, b = d[f"Wq{i}"], d[f"bq{i}"]
            if W.dtype != np.int8: fail(f"Wq{i} must be int8, it is {W.dtype}")
            if np.abs(W.astype(int)).max() > qmax: fail(f"Wq{i} has values outside +-{qmax} for {bits}-bit weights")
            if not np.issubdtype(b.dtype, np.integer): fail(f"bq{i} must be integers (int32), it is {b.dtype}")
            if np.abs(b.astype(np.int64)).max() >= 2 ** 31: fail(f"bq{i} does not fit in int32")
            if b.shape != (W.shape[0],): fail(f"bq{i} must have {W.shape[0]} values")
            if float(d[f"w_scale{i}"]) <= 0 or float(d[f"in_scale{i}"]) <= 0: fail(f"scales of layer {i} must be positive")
            h += [arr(f"LAYER{i}_W", W, "int8_t", 32), arr(f"LAYER{i}_B", b.astype(np.int32), "int32_t")]
            if i < n - 1:
                req.append(np.float32(float(d[f"in_scale{i}"]) * float(d[f"w_scale{i}"]) / float(d[f"in_scale{i+1}"])))
        out_scale = np.float32(float(d[f"in_scale{n-1}"]) * float(d[f"w_scale{n-1}"]))
        h += [f"static const float IN_SCALE = {np.float32(float(d['in_scale0'])):.9g}f;",
              arr("REQUANT", np.array(req, np.float32), "float"),
              f"static const float OUT_SCALE = {out_scale:.9g}f;",
              f"static const int8_t *const MLP_W[{n}] = {{{', '.join(f'LAYER{i}_W' for i in range(n))}}};",
              f"static const int32_t *const MLP_B[{n}] = {{{', '.join(f'LAYER{i}_B' for i in range(n))}}};"]
        summary = f"int8 storage, {bits}-bit weights"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(h) + "\n")
    params = sum(W.size + W.shape[0] for W in Ws)
    print(f"wrote {a.out}: model '{name}', {summary}, layers {' -> '.join(map(str, sizes))}, {params:,} parameters")
    print("now upload doorbell_gesture/doorbell_gesture.ino, then run run_on_board.py")


if __name__ == "__main__":
    main()
