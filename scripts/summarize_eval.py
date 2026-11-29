#!/usr/bin/env python
"""Collect ns-eval JSON files into one CSV and print per-method mean +/- SD.

Usage
  python scripts/summarize_eval.py /path/GH2024/ns_eval_3d_models -o reconstruction_metrics.csv
  python scripts/summarize_eval.py ROOT --videos results/paper_scene_list.txt

Pass --videos with a list of video stems to restrict the summary to a subset
(e.g. the scenes reported in the paper's reconstruction table).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

METRICS = ["psnr", "ssim", "lpips", "fps"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_root")
    ap.add_argument("--videos", default=None, help="text file with one video stem per line")
    ap.add_argument("-o", "--out", default="reconstruction_metrics.csv")
    a = ap.parse_args()

    keep = None
    if a.videos:
        keep = {l.strip() for l in Path(a.videos).read_text().splitlines() if l.strip()}

    rows = []
    for f in sorted(Path(a.eval_root).glob("*/*_eval/*.json")):
        if keep is not None and f.stem not in keep:
            continue
        j = json.loads(f.read_text())
        rows.append({"pot": f.parts[-3].replace("_ns_eval", ""), "video": f.stem,
                     "method": j.get("method_name"), **{m: j["results"][m] for m in METRICS}})

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pot", "video", "method", *METRICS])
        w.writeheader()
        w.writerows(rows)

    for method in sorted({r["method"] for r in rows}):
        sub = [r for r in rows if r["method"] == method]
        stats = ", ".join(
            f"{m} {st.mean(r[m] for r in sub):.3f} +/- {st.stdev(r[m] for r in sub) if len(sub) > 1 else 0:.3f}"
            for m in METRICS)
        print(f"{method:<11} n={len(sub):<4} {stats}")
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
