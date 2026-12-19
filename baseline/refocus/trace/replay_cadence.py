"""Compare reporting policies on the archived PCB cadence and the synchronous dispatch scenario."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
INPUT = HERE/"inputs"
OUTPUT = HERE/"results"
sys.path.insert(0, str(HERE/"model"))
import trace_replay as tr

PAIR_KEYS = ["tasks_per_panel","cohort","deadline_ms","seed","policy"]


def load_pool(cohort):
    with np.load(INPUT/f"{cohort}.npz", allow_pickle=False) as data:
        cal = data["cal_defective_sums"]
        cuts = {}
        for pct, expected in ((1, "stricter_cut"), (5, "historical_cut")):
            ranks = np.flatnonzero(binom.cdf(np.arange(len(cal)),len(cal),pct/100) <= .05)
            cuts[pct] = int(np.sort(cal)[ranks[-1]]) if len(ranks) else 0
            assert cuts[pct] == int(data[expected])
        names = data["names"]
        profiles = dict(zip(names,data["profiles"]))
        pool = (data["scores"], data["bad"], names[data["indices"]], profiles, data["masks"],
                data["timers"], cuts[1])
        return pool, cuts


def main():
    OUTPUT.mkdir(exist_ok=True)
    panel = pd.read_csv(INPUT/"panel_times.csv")
    assert len(panel)==97 and panel.n_board_ids.eq(8).all()
    (shift,times), = tr.chronology(INPUT/"panel_times.csv")
    gaps = np.diff(times)
    assert gaps.min()/1e6 > max(tr.BUDGETS) + 1000
    rows,checks = [],0
    with TemporaryDirectory() as directory:
        engine = tr.archived.library(Path(directory)/"queue.so")
        for ci, cohort in enumerate(tr.COHORTS):
            pool,cuts=load_pool(cohort)
            for size in (1,8):
                times_original=np.repeat(tr.perm_offsets(gaps,0,shift),size)
                times_shuffled=np.repeat(tr.perm_offsets(gaps,1,shift),size)
                for seed in tr.TEST_SEEDS:
                    sample=tr.marks(pool,len(times_original),seed,shift,ci)
                    for pct,cutoff in cuts.items():
                        condition=(*sample[:-2],cutoff,sample[-1])
                        for deadline in tr.BUDGETS:
                            for pos,policy in enumerate(("eager","staged")):
                                original=tr.simulate(engine,times_original,condition,deadline,pos)
                                shuffled=tr.simulate(engine,times_shuffled,condition,deadline,pos)
                                assert original == shuffled
                                checks+=1
                                rows.append((pct,cutoff,size,cohort,deadline,seed,policy,*original))
    counts=pd.DataFrame(rows,columns=["calibration_pct","cutoff",*PAIR_KEYS,*tr.RAW_COLS])
    reference=pd.read_csv(INPUT/"archived_strict_counts.csv.gz").set_index(PAIR_KEYS).sort_index()
    regenerated=counts.loc[counts.calibration_pct==1].set_index(PAIR_KEYS).sort_index()
    pd.testing.assert_frame_equal(reference,regenerated[tr.RAW_COLS],check_dtype=False)
    assert (counts.bytes == 53*counts.reports + 32*counts.polls).all()
    assert (counts.good_n+counts.defective_n == len(panel)*counts.tasks_per_panel).all()
    counts.to_csv(OUTPUT/"cadence_seed_counts.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    receipt = dict(archived_1pct_rows_matched=len(reference),original_vs_shuffled_checks=checks,
                   paired_simulation_seeds=len(tr.TEST_SEEDS),panels=len(panel),
                   min_interpanel_gap_ms=float(gaps.min()/1e6),largest_deadline_ms=max(tr.BUDGETS))
    (OUTPUT/"checks.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt)


if __name__ == "__main__":
    main()
