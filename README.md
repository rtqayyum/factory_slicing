# Five-camera inspection reporting experiments

A station with five views of each part can start all cameras at once or request additional views only when it needs their scores. This repository contains the simulation code, frozen detector outputs, measured single-host timings and statistical results used to compare those choices on MANTA-Tiny and Real-IAD.

## Experiments and results

| Question | Code and numerical evidence |
| --- | --- |
| When does staging save traffic, reduce latency or release more good parts on time at 5, 10, 15 and 20 ms? | [Fixed-policy replay, two-wave and poll-cost controls](baseline/README.md) · [24-condition results](baseline/directcmp/comparison/data/Comparison.csv) |
| Do the conclusions change with observed panel-arrival spacing or measured worker response times? | [Bitron cadence replays](baseline/refocus/trace/) · [single-host TCP trials, original logs and paired summaries](baseline/directcmp/host/) |
| Does live queue information improve upon fixed rules? How sensitive are the results to the detector, offered load and packet order? | [Rule selection, EDF, detector transfer, erasure bounds and sensitivity](revision_v2/README.md) |
| How do confidence bounds, operating costs and the cost of sending the initial command change the choice? | [Screening, operating points and dispatch comparisons](revision_v3/README.md) |
| Does the queue-aware rule beat a preconfigured mixture on fresh traffic? Does the timing of its switches matter? | [Paired replay, sequence exchange and image-pool resampling](preconfigured/README.md) · [seed-level counts](preconfigured/published/experiment/) · [pooled estimates and intervals](preconfigured/published/statistics/) |

The 40-stream Real-IAD comparison reuses 3,794 held-out parts. At an offered 1,100 parts/s and 20 ms with local starts, the preconfigured mix and queue rule issued timely release commands for 95.30% and 93.35% of good presentations, respectively. Their escape rates were 3.20% and 3.14%. Among the four local-start policies in that comparison, only immediate all-five met both frozen limits. For an exact count-based reconstruction, run the quick check below. Replay times end at the station command. The host trial separately times the last requested reply on TCP loopback.

## Reproduce

Use Linux with Python 3.12 and a C++17 compiler. Each suite's README gives the full regeneration command, output directories and independent checks. To check the bundled evidence from the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r revision_v2/requirements.txt
(cd baseline && python run.py --verify-only)
(cd revision_v2 && python run_all.py --verify-only)
(cd revision_v3 && python run_all.py --verify-only)
(cd preconfigured && python reproduce.py --check-only)
python plot_updates/render.py --output-dir rebuilt-plots --format pdf
```

The plotting command rebuilds the single-host completion-time and frozen-policy comparison figures. Other plotting programs are included with their experiments. Data access links and dataset-specific reuse terms are in the [source attribution](baseline/DATA_SOURCES.md). Obtain original inspection images from the dataset providers to repeat image-level model fitting. The frozen numerical inputs suffice to reproduce the reporting comparisons.
