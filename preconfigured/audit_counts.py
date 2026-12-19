"""Audit V5 held-out counts and reconstruct the primary contrast from first principles."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


def rows(path):
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def pooled_cost(totals):
    n, good, bad, released_good, released_bad, timeouts, wire_bytes = totals
    return (1 - Fraction(released_good, good) + 5 * Fraction(released_bad, bad)
            + Fraction(wire_bytes, 2650*n) + Fraction(timeouts, 4*n))


def audit(seed_path, choice_path):
    cells = {(rate, deadline) for rate in (250, 900, 1100) for deadline in (5, 10, 15, 20)}
    seeds = set(range(740000, 740040))
    chosen = rows(choice_path)
    selections = {(int(r['rate']), int(r['deadline'])): r for r in chosen}
    assert len(chosen) == len(cells) and set(selections) == cells

    observed = set()
    blocks = defaultdict(set)
    counts = defaultdict(lambda: [0]*7)
    denominators = {}
    for row in rows(seed_path):
        rate, deadline = int(row['rate']), int(row['deadline'])
        seed, role = int(row['seed']), row['role']
        cmd, path_ms = int(row['command_bytes']), float(row['path_ms'])
        group = (rate,deadline,role,cmd,path_ms)
        key = (*group, seed)
        assert (rate,deadline) in cells and seed in seeds and key not in observed, key
        observed.add(key)
        blocks[group].add(seed)
        assert role in {'queue','mix','matched','all'}
        assert (cmd,path_ms) in {(0,0.),(8,.25),(32,.25)}
        if cmd: assert rate == 1100 and deadline in (10,20)
        values = tuple(int(row[f]) for f in ('n','good','bad','gr','br','to','nbytes'))
        n,g,b,rg,rb,t,wire = values
        assert n == 3000 and min(values)>=0 and n == g+b and rg<=g and rb<=b and rg+rb+t<=n
        population_key=(rate,deadline,seed)
        if population_key in denominators:
            assert denominators[population_key]==(n,g,b), population_key
        else:
            denominators[population_key] = (n,g,b)
        for j,val in enumerate(values):
            counts[group][j] += val
    assert all(actual == seeds for actual in blocks.values())
    for rate, deadline in cells:
        for role in ('queue','mix','matched','all'):
            assert (rate,deadline,role,0,0.) in counts
    primary = {arm:counts[(1100,20,arm,0,0.)] for arm in ('queue','mix','matched','all')}
    cc = {arm:pooled_cost(ns) for arm,ns in primary.items()}
    return {
        'fresh_seeds':len(seeds), 'held_out_rows':len(observed), 'cells':len(cells),
        'scored_presentations_per_cell_per_complete_arm':len(seeds)*3000,
        'primary_cell':{'rate_per_s':1100,'deadline_ms':20,'initial_command':'local'},
        'count_order':['n','good','bad','gr','br','to','nbytes'],
        'primary_counts':primary,
        'primary_costs':{arm:float(c) for arm,c in cc.items()},
        'primary_improvement_mix_minus_queue':float(cc['mix']-cc['queue']),
        'matched_minus_queue':float(cc['matched']-cc['queue']),
        'all_minus_queue':float(cc['all']-cc['queue']),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=Path, required=True)
    parser.add_argument('--choices',type=Path, required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=audit(args.seeds,args.choices)
    printed=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(printed)
    print(printed,end='')
