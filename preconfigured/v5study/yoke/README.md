# Queue-state alignment control

At Real-IAD, 1,100 parts/s and the 20 ms deadline, we paired the 40 fresh traffic streams consecutively by seed (740000 with 740001, and so forth). Both policies had local starts. For each pair, the two complete live switch sequences exchanged places. The donor's stage/all-five bit was assigned by arrival ordinal. Each target used its own product's greedy first group, arrival times, five camera scores, compute draws and report erasures. Its own FIFO evolved under the donated decisions. The 500 warm-up arrivals were included in the swap and removed from the statistics exactly as in the main trial. Replaying each stream's own live sequence reproduced its per-arrival outcomes, times, bytes, polls and backlog exactly.

This offline comparison conditions on the observed collection of switch sequences. The donor sequence is unavailable to an operational controller ahead of time. Reported uncertainty resamples the 20 independent seed pairs, keeps all four target × policy outcomes together, and recomputes class rates and the weighted reference cost from pooled counts. Each interval uses 10,000 percentile bootstrap draws and refers to its specified endpoint.

Run from the V5 code root:

```bash
python yoke/run_yoke.py --v2 /path/to/extracted/revision_v2 --out yoke/results
```

The `branch_sequences.csv.gz` file records the 3,500 original stage decisions per stream in little-bit-order packed hexadecimal form. Decode with `np.unpackbits(np.frombuffer(bytes.fromhex(s),dtype=np.uint8),bitorder="little")[:3500]`. The assigned donor is identified in each row. `yoke_seed_counts.csv` contains per-arm scored counts and branch diagnostics. The six endpoints and their dyad-bootstrap intervals are in `yoke_contrasts.csv`.

With 120,000 scored presentations per arm, the swap preserved 98,981 staged starts and 291 within-scored-stream transitions but changed which branch served 34,158 arrivals (28.465%). The donor-sequence cost minus the live-rule cost was +0.00175 (95% interval −0.00149 to +0.00452). The interval includes zero. The donor sequence used 0.998 more bytes per part on average (0.376 to 1.677; pointwise interval). The result concerns the fixed benchmark image pool, workload model, selected rule and local trigger.
