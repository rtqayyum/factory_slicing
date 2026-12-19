"""Rebuild the three Real-IAD scheduling input tables from the image study's outputs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "manta_detector/src"))
import transport


def adapt(native_scores, native_timing, output):
    scores = pd.read_csv(native_scores)
    products = set(json.loads((ROOT / "source.json").read_text())["products"])
    if set(scores["product"]) != products or set(scores["view"]) != set(range(1, 6)):
        raise ValueError("Expected all five views of the pinned 15-product cohort")
    ids = dict(zip(sorted(scores.part.unique()), range(scores.part.nunique())))
    scores["idx"] = scores.part.map(ids)
    scores["camera"] = scores.view - 1
    scores["domain"] = "industrial"
    scores["split"] = scores["split"].replace("time", "ordered")
    scores["stage"] = scores["group"]
    scores[["idx", "camera", "bytes"]].drop_duplicates().to_csv(output / "payload.csv.gz", index=False)
    scores.drop(columns=["group", "part", "view", "bytes"]).to_csv(output / "predictions.csv.gz", index=False)
    timing = pd.read_csv(native_timing).query("server == 0").copy()
    timing["camera"] = timing.view - 1
    timing["idx"] = timing.part.map(ids)
    if timing.idx.isna().any():
        raise ValueError("A profiling part is missing from the native predictions")
    timing["ms"] = timing.infer + timing.pack
    timing[["product", "camera", "idx", "bytes", "ms"]].to_csv(output / "runtime.csv.gz", index=False)


def schedules(output):
    """Select the same groups and timers using the original design and calibration functions."""
    scores = pd.read_csv(output / "predictions.csv.gz")
    timing = pd.read_csv(output / "runtime.csv.gz")
    rows = []
    for split, subset in scores.groupby("split"):
        details = []
        for product, group in subset.groupby("product"):
            _, design, design_bad = transport.stage(group, "design")
            _, calibrate, cal_bad = transport.stage(group, "cal")
            three_mask = transport.best_three(group)
            details.append((product, design, design_bad, calibrate[cal_bad], three_mask))
        calibration_total = np.concatenate([cal.sum(axis=1) for _, _, _, cal, _ in details])
        design_total = np.concatenate([design[bad].sum(axis=1) for _, design, bad, _, _ in details])
        calibration_three = np.concatenate([cal[:, transport.mask(mask)].sum(axis=1)
                                            for _, _, _, cal, mask in details])
        final_cut = transport.cutoff(calibration_total)
        design_cut = transport.cutoff(design_total)
        three_cut = transport.cutoff(calibration_three)
        for product, design, bad, _, three_mask in details:
            samples = timing[timing["product"] == product]
            profiles = [samples.loc[samples.camera == v, "ms"].to_numpy() for v in range(5)]
            seed = 7813 + sum(map(ord, product))
            draws = transport.draws(seed, len(design), 8, profiles)
            q, y = np.tile(design, (8, 1)), np.tile(bad, 8)
            feedback = transport.design(q, y, design_cut, draws, transport.PRIMARY, False)
            timer = transport.design(q, y, design_cut, draws, transport.PRIMARY, True)
            rows.append((split, product, final_cut, design_cut, three_cut, *feedback, *timer, three_mask))
    names = ["split", "product", "cut", "design_cut", "three_cut", "feedback_mask",
             "feedback_timer", "timer_mask", "timer_fraction", "three_mask"]
    pd.DataFrame(rows, columns=names).to_csv(output / "schedules.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "inputs/native_predictions.csv.gz", help="native output from src/fit.py")
    parser.add_argument("--timing", type=Path, default=ROOT / "inputs/timing_design.csv.gz")
    parser.add_argument("--output", type=Path, required=True, help="fresh directory for scheduling tables")
    parser.add_argument("--verify-frozen", action="store_true", help="compare all table values to the archived baseline")
    opts = parser.parse_args()
    opts.output.mkdir(exist_ok=False, parents=True)
    adapt(opts.predictions, opts.timing, opts.output)
    schedules(opts.output)
    if opts.verify_frozen:
        for filename in ("predictions.csv.gz", "runtime.csv.gz", "schedules.csv"):
            actual = pd.read_csv(opts.output / filename)
            reference = pd.read_csv(ROOT.parent / "derived/Real-IAD" / filename)
            pd.testing.assert_frame_equal(actual, reference, check_exact=True, check_dtype=False)
            print(f"Matched {len(actual):,} records: {filename}")


if __name__ == "__main__":
    main()
