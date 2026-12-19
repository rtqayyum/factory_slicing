"""Build the discordance plot's input from matched event summaries."""
import argparse
from pathlib import Path
import pandas as pd


def prepare(replay, output):
    totals = pd.read_csv(replay / "summary.csv")
    counts = pd.read_csv(replay / "paired.csv")
    totals = totals[(totals.cohort == "Real-IAD") & (totals.rate_parts_s == 1100) & (totals.policy == "eager")]
    counts = counts[(counts.cohort == "Real-IAD") & (counts.rate_parts_s == 1100)]
    keys = ["cohort", "rate_parts_s", "deadline_ms"]
    discordant = ["staged_only_good_releases", "eager_only_good_releases",
                  "staged_only_defective_releases", "eager_only_defective_releases"]
    result = totals[keys + ["good_presentations", "defective_presentations"]].merge(
        counts[keys + discordant], on=keys, validate="one_to_one").sort_values("deadline_ms")
    if list(result.deadline_ms) != [5, 10, 15, 20]:
        raise ValueError("Expected all four deadlines for the high-load Real-IAD experiment")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.drop(columns=["cohort", "rate_parts_s"]).to_csv(output, index=False)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=here.parent / "replay/results")
    parser.add_argument("--output", type=Path, default=here / "data/discordance.csv")
    args = parser.parse_args()
    prepare(args.replay, args.output)
