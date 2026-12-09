"""
run_on_board.py -- every measurement for the model that is on the board right now.

    python run_on_board.py --team 7 --port COM5

Run it once after uploading each model. It:
  1. reads INFO (which model, how big)
  2. streams your 120 held-out test windows and records the board's answers,
     once with every kernel the model can use (c; and for int8 also ansi and simd)
  3. puts the weights in flash, then SRAM, then PSRAM, and with every kernel times
     200 warm inferences and 100 cold ones (cache emptied before each)
and saves everything in results_<model>.json for the notebook.
"""
import argparse
import json
import sys
import time

import numpy as np

from board_link import Board
from team_motion import GESTURES, get_window, test_list


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--cold", type=int, default=100)
    a = ap.parse_args()

    b = Board(a.port)
    info = b.info()
    name, kernels = info["model"], info["kernels"].split(",")
    print(f"board model: {name} ({info['model_type']}, {info['weight_bits']}-bit weights), "
          f"{info['model_bytes']:,} bytes of weights and biases")
    if name == "demo":
        print("  (this is the demo model: upload one of your own before you measure)")

    tl = test_list(a.team)
    windows = [get_window(a.team, w, test=True) for w, _ in tl]
    labels = np.array([GESTURES.index(g) for _, g in tl])

    res = dict(team=a.team, model=name, info=info, accuracy={}, answers={}, scores=None, bench=[], place_errors={})
    b.cmd("PLACE flash")
    for k in kernels:
        print(b.cmd(f"KERNEL {k}"))
        preds, summary = b.stream(windows)
        ans = np.array([p["cls"] for p in preds])
        res["accuracy"][k] = round(float((ans == labels).mean()), 4)
        res["answers"][k] = ans.tolist()
        if k == "c": res["scores"] = [[round(v, 5) for v in p["scores"]] for p in preds]
        print(f"  kernel {k:5s}: accuracy {res['accuracy'][k]:.3f} on {len(labels)} held-out windows")
    for k in kernels[1:]:
        same = int((np.array(res["answers"][k]) == np.array(res["answers"]["c"])).sum())
        print(f"  {k} gives the same answer as c on {same}/{len(labels)} windows")

    for place in ("psram",):
        r = b.cmd(f"PLACE {place}")
        if not r.startswith("OK"):
            res["place_errors"][place] = r
            print(f"  {r}")
            continue
        for k in kernels:
            b.cmd(f"KERNEL {k}")
            for cold, n in ((0, a.warm), (1, a.cold)):
                r = b.cmd(f"BENCH n={n} cold={cold}", timeout=120)
                if not r.startswith("BENCH"):
                    print("  ", r); continue
                d = dict(kv.split("=", 1) for kv in r[6:].split())
                row = dict(place=place, kernel=k, cold=cold, avg_us=float(d["avg_us"]), min_us=int(d["min_us"]), max_us=int(d["max_us"]))
                res["bench"].append(row)
                print(f"  {place:5s} {k:5s} {'cold' if cold else 'warm'}: {row['avg_us']:9.1f} us average "
                      f"(min {row['min_us']}, max {row['max_us']})")
    b.cmd("PLACE flash"); b.cmd("KERNEL c")
    out = f"results_{name}.json"
    json.dump(res, open(out, "w"), indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
