# Fixed reporting and host measurements

These experiments compare starting all five cameras immediately with starting a frozen product-specific group and polling for the rest. Every paired comparison uses the same incoming parts, labels and five-view scores. MANTA-Tiny contributes 7,602 held-out parts and Real-IAD contributes 3,794. The replay covers 250, 900 and 1,100 arrivals/s at 5, 10, 15 and 20 ms. Each of the 20 paired seeds per condition contributes 3,000 presentations after 500 warm-up arrivals.

## Reproduce

Use Linux, Python 3.12 and a C++17-capable `g++`. From this directory, run the following in a virtual environment. Both reproduction commands run offline after dependency installation. Choose fresh output directories.

```bash
python -m pip install -r requirements.txt
python run.py --verify-only
python run.py --workers 4 --output ../rebuilt-fixed
python verify_controls.py --workers 4 --output ../rebuilt-controls
```

The first check rebuilds the frozen scheduling inputs from six derived prediction, schedule and processing-time tables. The replay compares each regenerated per-arrival array with its archived digest, rebuilds operational errors, timing distributions, byte counts and paired uncertainty intervals, and checks the numerical outputs. The control run regenerates the unconditional second-wave intervention, original and shuffled PCB-panel cadence comparisons, and the poll-cost table. Plot scripts render figures into the output directory.

## Results and inputs

| Experiment | Where to look |
| --- | --- |
| Fixed staging versus all five, including latency, false holds, defect releases, and byte savings in all 24 conditions | [Combined results](directcmp/comparison/data/Comparison.csv), [summary builder](directcmp/comparison/build_comparison.py) |
| Paired replay, event accounting and FIFO unit checks | [Simulator and fixtures](directcmp/replay/), [seed-level counts](directcmp/replay/results/seed_counts.csv.gz), [paired effects](directcmp/replay/results/paired.csv) |
| Class-specific outcomes and error intervals | [Operational confusion counts](directcmp/metrics/results/operational_confusion.csv), [paired error and traffic effects](directcmp/metrics/results/paired_error_and_wire_effects.csv) |
| Deadline curves and paired latency intervals | [Good-release curves](directcmp/latencyfig/results/good_release_curves.csv), [intervals](directcmp/latencyfig/results/latency_quantile_intervals.csv) |
| Immediate all-five, unconditional two-wave and score-dependent second wave | [Busy-link summary](directcmp/checks/inputs/busy_two_wave.csv), [simulation design and code](refocus/mechanism/), [full seed counts](refocus/mechanism/results/seed_counts.csv.gz) |
| Control-message cost and calibration sensitivity | [Poll-cost results](refocus/controls/control_cost.csv), [calibration and link grid](refocus/analysis/shared_link_cells.csv) |
| Later Bitron panel cadence, original and permuted inter-panel gaps, one job and eight simultaneous jobs per panel | [Panel clock](refocus/trace/inputs/panel_times.csv), [replay code](refocus/trace/replay_cadence.py), [full seed counts](directcmp/checks/inputs/cadence_counts.csv.gz), [10 ms summary](directcmp/checks/inputs/recorded_cadence.csv) |
| Measured TCP loopback, product-specific policy (304 parts × 3) and separate fixed-two policy (400 parts × 3) | [Endpoints and trial design](directcmp/host/README.md), [recorded trials](directcmp/host/inputs/), [paired results](directcmp/host/results/host_policy_comparison.csv) |

A timely good release is a good-labeled part authorized by its deadline. A defective release uses defective-labeled arrivals as its denominator. The host product-specific endpoint measures elapsed time to drain all requested replies on one machine. Capture, external network and gate actuation lie outside that clock. The Bitron record supplies panel timestamps. Part labels and scores in that replay come from the two inspection benchmarks.

Original score derivation code is available for [MANTA-Tiny](sources/manta_detector/README.md) and [Real-IAD](sources/realiad_detector/README.md). The Real-IAD recipe also rebuilds the scheduling tables from the native score and timing records. Reproducing the scheduling comparisons requires only the frozen numerical inputs provided here. Data attribution, access terms and transformations are in [DATA_SOURCES.md](DATA_SOURCES.md).
