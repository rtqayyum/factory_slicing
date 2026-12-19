# Development-frozen operational-cost comparison

From the experiment root, run `python primary/run.py --workers 4`. The script reads the six archived source tables through `research/engine.py`, compiles the event replay on first use, fits camera order only on fit-part labels, selects policies on separate design parts, and evaluates the frozen choices on test parts. The `--summarize-only` option regenerates statistics and the figure from the stored seed records.

The reference cost is the held-good fraction plus five times the escaped-defect fraction, 0.10 times bytes per part divided by 265, and 0.25 times the fraction of presentations unresolved at the deadline. All probability terms use the denominator described in the manuscript. The 15 candidate rules include three static policies and 12 backlog switches. The remaining controls use an unconditional second wave, a random first group, and the best single camera first.

Each candidate sees the same 8 design or 20 test seed sequences, 3,500 arrivals per seed and a 500-arrival warm-up. Current arrival labels, future service draws and remaining-view scores are unavailable to the online rule. `selected_rules.csv` is written before any test replay. Reusing an image in a different workload replicates an inspection presentation from a fixed image pool.

## Output files

- `partition_and_order.json` records grouped fit/design/test counts and greedy camera orders.
- `development_seeds.csv.gz` contains design results for every candidate.
- `selected_rules.csv` contains all 192 scenario and load/deadline selections plus the comparison restricted to the static library. A false `qualified` flag triggers all-five fallback and identifies a condition without an admissible rule.
- `test_seeds.csv.gz` contains paired class-specific counts and bytes for every control and frozen selection at the 20 test seeds.
- `all_arms_heldout.csv` aggregates each evaluated test policy, including controls.
- `heldout_selections.csv` evaluates the design-frozen limits and decisions for each scenario.
- `cost_intervals.csv` gives paired selected-rule cost improvements versus all-five and the development-selected best static under the same gates. Columns low and high use a simultaneous 95% bootstrap family of 48 contrasts.
- `switch_times.csv` gives pooled median and 95th-percentile decision times for the two conditions selecting a queue-dependent branch. Regenerate separately with `python primary/latencies.py`.
- `summary.json` gives counts across operating cells. The replay also generates an operating-cell plot.

The random first group matches the size of the frozen product group for each arriving item. The greedy group chooses each next view on the fitting partition to minimize empirical binary-label conditional entropy using per-camera quartile bins. The single-view control uses the first greedy camera and can still request its four remaining views. The sensitivity across cost weights re-runs selection only on the saved design counts. The alternate-detector and link experiments reuse the nominal frozen selections through `study.load_rules` and `study.run_arm`.
