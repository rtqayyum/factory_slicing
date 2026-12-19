# Measured host comparison at a 10 ms inspection deadline

Run `python directcmp/host/analyze.py` from the replication root. When the folder is distributed separately, run `python analyze.py` from this directory. NumPy, pandas and Matplotlib are required. The supplied trial records are sufficient for this offline reanalysis. The instrumentation sources document the measurement boundary and do not need to be executed.

## Product-specific policy

The main comparison uses the original MANTA-Tiny five-camera experiment. A station and five camera-worker processes ran over TCP loopback on one Linux host using preloaded JPEGs. Within each matched part and repetition the implementation randomized policy order. All reported view scores were checked against their frozen offline values. Each of 38 products contributed four labeled good and four labeled defective parts. All 304 parts had three measured repetitions per policy (912 presentations per policy). The complete five-score detector used cutoff 12 for every product. The `timer` arm used the previously selected first cameras and triggers for each product. The all-five `eager` arm requested every camera at the start. Both retained the same detector.

The station logged the time from its first request until all requested replies had been drained. A sufficient score could arrive earlier. The exact-policy log contains the release decision at 10 ms and each trial's drain time, with no first-certificate timestamp or actuator clock. The experiment started with captures already in memory and ran isolated parts on one machine. It does not supply field-link, exposure or physical-release latency.

| Endpoint | All five at once | Selected stages | Staged minus all five (paired 95% interval) |
|---|---:|---:|---:|
| Response payload, bytes/part | 80.00 | 55.47 | −24.53 [−26.53, −22.63] |
| Framed application bytes/part | 125.00 | 86.68 | −38.32 [−41.45, −35.36] |
| Median drain time, ms | 4.96 | 4.19 | −0.77 [−1.13, −0.44] |
| 95th percentile drain time, ms | 7.20 | 8.94 | +1.74 [+1.36, +2.10] |
| Good presentations held, % | 48.68 | 49.78 | +1.10 [0.00, +2.41] percentage points |
| Defective presentations released, % | 5.92 | 5.70 | −0.22 [−0.66, 0.00] percentage points |

Payload here counts the 16-byte reply frame for each requested camera. Framed application totals additionally account for one 5-byte station command and one 4-byte length header per requested camera. Link-layer headers, TCP/IP overhead, setup and any external camera triggers are outside this accounting. The modeled shared FIFO uses a different on-wire charge. Its numerical bytes per part should be compared within that experiment.

The full detector alone would hold 219 of the 456 good presentations. Three additional good presentations with all five, and eight with staging, lacked a certifiable pass by the deadline. Of the 27 defective presentations the full detector would authorize, all five released 27 and staged released 26. The one fewer observed escape is attributable to a hold of a part that both scoring implementations would otherwise accept. The balanced engineering panel is distinct from the larger benchmark mix.

## Separate fixed two-camera implementation

A separate instrumented session processed 400 parts from two MANTA products, three repetitions per part, on TCP loopback. Both arms used cutoff 12. This staged implementation universally started cameras 0 and 1 (mask 3). The learned masks on these products were 17 and 20. The session directly clocks first certifying evidence and drain time for its own implementation. It cannot supply a missing decision timestamp for the selected-policy trials.

For that fixed policy only, define effective decision time as the first evidence time if timely, or 10 ms for the timeout disposition. The 10 ms fallback is assigned analytically rather than timestamped at a physical actuator. Three staged trials had no observed certificate even after outstanding requests finished. The all-five versus fixed-stage median effective times were 2.63 and 3.92 ms. The corresponding 95th percentiles were 5.74 and 8.53 ms. Timeout dispositions increased from 8/1,200 to 40/1,200. Mean application traffic fell from 70.00 to 51.24 B/part under the fixed-stage implementation's 1-byte score, 5-byte command and 8-byte reply header. Application totals across these two host sessions use their own protocol formats. Timeouts affect the denominators only through their recorded dispositions.

## Uncertainty and files

Intervals are pointwise percentiles of 10,000 matched nonparametric bootstrap draws. Part IDs are sampled with replacement within product and truth strata with the number of sampled parts per stratum held fixed. Each selected part contributes all three repetitions of both arms. Percentages include all presentations of the applicable truth class. Quantile effects are differences of two marginal quantiles in the same paired draw. These intervals capture variation among sampled parts conditional on the host session, class balance and product composition. They do not describe between-shift or between-plant variability. Degenerate interval endpoints with rare paired discordances warrant care.

- `inputs/selected_policy_host.csv.gz` is the complete recorded MANTA host table from `review_inputs/inspection_study/results/hardware.csv.gz`; `inputs/manta_schedules.csv` supplies the selected views and cutoff.
- `inputs/fixed_two_view_host.csv.gz` and `inputs/fixed_two_view_environment.json` originate in `followup/fiveview_timing/manta/`.
- `instrumentation/` contains the two original host collectors. They document clocks, frame sizes, score verification, trial order and reporting logic.
- `results/host_policy_comparison.csv` reports every arm value and paired effect for both sessions. The two session-specific count tables retain independent part counts, presentation counts, full-score passes and observed releases by class.
- Running the analysis generates `results/selected_host_drain.pdf`, which compares the empirical completion-time distributions through 15 ms in the selected-policy panel. Markers show the median and 95th percentile.
- `results/verification.json` records hashes, counts, policy masks and missingness checks.
