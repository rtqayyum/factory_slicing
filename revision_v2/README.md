# Fixed and queue-aware camera reporting

This directory contains the development-frozen comparison of fixed and queue-dependent rules on MANTA-Tiny and Real-IAD. It includes scored benchmark parts, processing profiles, aggregate results and seed-level measurements. See [source attribution and data terms](research/data/UPSTREAM_PROVENANCE.md) before reusing the derived data.

With Python 3.12, g++ (C++17), and the Python packages in `requirements.txt`, run from this directory:

```sh
python run_all.py --verify-only
python run_all.py --workers 4 --output ../rerun-v2
```

The first command checks release file hashes. The second recreates and compares numerical results in a temporary worktree and saves the checked results and regenerated charts in a new directory. The original fixed-policy run is in the sibling `baseline` suite.

| Directory | Experiment |
|---|---|
| `research` | FIFO engine, scored input data and reference event-parity check |
| `primary` | Fixed policies, queue-aware switches, single-view, unconditional polling, random group, and greedy first-group controls |
| `edf` | Nonpreemptive all-five EDF and FIFO on the same offered reports |
| `confirmation` | Frozen choices on fresh traffic |
| `sensitivity` | Compute, link, polling and traffic perturbations |
| `detector` | Transfer of staging to two alternative score sources |
| `audit` | Independent rule selection, image resampling and analytical erasure envelope |

The archive contains no benchmark images. Each seed samples presentation identities from a held-out pool. Numbers in `results` are station decisions in replay. Local plotting programs recreate charts from the numeric outputs.
