# Reproduce the V5 comparison of queue-aware and open-loop reporting

This release accompanies *Early Inspection Decisions from Partial Camera Reports in Industry 4.0 Production Lines*. It includes the frozen V3 rules and derived Real-IAD inputs needed to regenerate the new V5 experiments, together with source, the study plan and numerical results. The experiments replay five-camera reports and the communication link. The computation-time distributions come from the host measurements in the earlier study.

## Run the comparison

Keep the sibling `revision_v2` and `revision_v3` directories alongside this directory. Run the commands below from this directory. The full replay was tested on Linux with Python 3.12 and a C++17 compiler. The verification command uses only Python's standard library (3.11 or later).

```sh
python3 reproduce.py --check-only
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py --workers 4 --out rerun
```

The full command checks the release hashes, compiles the original FIFO engine, verifies reference results, repeats development selection and evaluates frozen policies. It reproduces the two-seed mechanism experiment, the image-pool sensitivity check, uncertainty intervals and the operating-point comparison plot. It writes to a new directory, then checks the numerical tables against **published/**. The default compiler is g++; the CXX environment variable selects a different C++17 compiler.

## Read the evidence

- **v5study/planning/analysis_plan.md** records the primary and secondary comparisons before evaluation.
- **published/experiment/** holds the eight-seed development counts, candidate screen, frozen rules, and fresh per-seed counts. Each of the 12 cells has 40 workload seeds with 500 warm-ups and 3,000 scored presentations per seed. Part images repeat across presentations.
- **published/statistics/** holds pooled arm results, paired contrasts, bootstrap intervals. A positive primary cost difference favors the V3 queue rule. The sign is selected open-loop cost minus queue-aware cost.
- **published/yoke/** records the complete action-sequence swap between independent pairs of test streams. The bootstrap resamples whole seed pairs.
- **v5study/image_sensitivity/plan.md** describes the separate bootstrap of distinct benchmark parts within product and label. See **published/image_sensitivity/** for results.
- **primary_count_audit.json** reconstructs the primary cost difference directly from integer counts using exact rational arithmetic. Its source is **audit_counts.py**.

## Provenance

The V3 replication archive has SHA-256 `a609a2a875c8e8ba88ad92e0b47a95d85258aac55bf6d2c88864de6e94d4c471`. **../revision_v2/** contains the original Real-IAD random/ordered score table, per-camera runtime profiles, reference rules, archived development counters and load routines. **../revision_v3/** preserves the original dispatch engine and reference counters. The numerical reference tables and the FIFO/dispatch kernels retain their original byte identities. This edition adds open-loop policy selection, paired controls, image resampling and analysis. The original benchmark attribution and CC BY-NC-SA 4.0 terms for derived numerical data appear in [the upstream data notice](../revision_v2/research/data/UPSTREAM_PROVENANCE.md). Original images remain with the dataset provider.
