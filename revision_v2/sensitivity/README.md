# Sensitivity to operating conditions

After the primary design has generated the frozen rules in `primary/results/selected_rules.csv`, run

```sh
python sensitivity/run_sensitivity.py
```

The program reads the same held-out image pools as the primary study and draws independent replay seeds 741301 through 741320. Each of the three anchor operating points uses the rule selected at its nominal settings for every perturbation. The two additional anchor settings, 1,100 parts/s at 10 and 20 ms, were chosen from the completed design selection to exercise both queue-dependent rules. No held-out sensitivity outcome is used for rule selection.

The nominal link rate, independent erasure probability, poll size, and compute-time multiplier are 2 Mbit/s, 0.02, 32 bytes, and 1, respectively. One-at-a-time levels are 1 and 4 Mbit/s, 0 and 0.10 erasure, 8 and 64 poll bytes, 0.5 and 2 times the recorded computation duration, and 0.5 and 1.25 times the anchor arrival rate. For synthetic bursty arrivals, alternate 20-gap blocks are scaled by 0.25 and 1.75 with a randomly chosen starting phase. The modified gaps are normalized to the same first and last arrival. For part-correlated erasure, a shared two-state Markov indicator marks all views from a part as erased or received. Its stationary probability of erasure is 0.02 and a run of affected parts has geometric mean length five. Link expiration still applies to every report. Other settings use independent erasure draws.

Results contain raw paired seed counts, pooled endpoints, class-specific and cost contrasts with 4,000 paired seed-bootstrap resamples, and tests of both frozen development thresholds at held-out point estimates. Intervals are pointwise and condition on the public score pool and the frozen policy. Nominal controls are repeated here with fresh seeds; they can differ slightly from the main analysis. Negative cost differences favor the row policy. The figure shows Real-IAD at 1,100 parts/s, where development selected an actual switching rule at both shown deadlines.
