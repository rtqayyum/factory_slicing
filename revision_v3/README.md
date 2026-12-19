# Simultaneous screening, operating costs and remote start commands

Use `revision_v2` alongside this directory. Its frozen rules, scored images and runtime records are shared across studies. Source credits, permission information and terms for derived data are in [UPSTREAM_PROVENANCE.md](../revision_v2/research/data/UPSTREAM_PROVENANCE.md).

Run with Python 3.12, g++ (C++17) and `requirements.txt` installed. From this directory:

```sh
python run_all.py --verify-only
python audit/check_v3.py --v2-root ../revision_v2
python run_all.py --workers 4 --output ../rerun-v3
```

The audit reconstructs admitted rules, frontier results and dispatch endpoints using released counts. The full runner repeats the three experiments on a temporary worktree, compares all numeric tables and saves them in a new output directory.

| Directory | Experiment |
|---|---|
| `guard` | Point versus simultaneous confidence screens with 48 development streams and two held-out traffic sets |
| `pareto` | Cost-weight sensitivity, nondominated alternatives and a frozen held-out operating example |
| `dispatch` | Local versus serialized first-group commands at 1,100 parts/s, including reinstatement of the original local-start model |
| `audit` | Count-based independent checks across the three suites |

Rates and timings describe the released host-profile-driven replay and its modeled communication paths.
