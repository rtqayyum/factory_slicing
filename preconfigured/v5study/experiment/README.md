# Paired comparison on Real-IAD

The frozen V3 rule is evaluated against two camera-start schedules that can be configured at both ends of the link. The optimized open-loop schedule minimizes the original loss on the original eight development streams within the original numerical yield and escape limits. Its library contains all-five and fixed or greedy staging at 5% increments through 100%. The other control uses the same stage type as V3 and its observed fraction of staged decisions among scored development arrivals. Each schedules the actual presentations with a shared hash of the block seed and enrollment ordinal; neither sees the current backlog, future arrivals, labels or scores when choosing whether to stage. On a new stream, the matched control's realized staging fraction can differ from V3's. Each arm sees its own endogenous service queue after assigning the first group.

Run from the companion package's root:

```bash
python v5study/experiment/run_experiment.py --output v5study/experiment/results --workers 4
```

Set `V5_V2_SOURCE` if the extracted `revision_v2` directory is located elsewhere. A C++17 compiler, NumPy, pandas and SciPy are required. Fresh test simulation starts after recording the development choices and freeze receipt. The `--phase develop` and `--phase test` options run those stages separately. The test path verifies the selection table and development checksums before evaluation.

The held-out outputs are seed-level sufficient counts for 40 modeled traffic blocks per Real-IAD condition. The 500 starting presentations in each 3,500-presentation stream warm the queue and the remaining 3,000 enter the endpoints. The original held-out part pool is reused. Columns `gr` and `br` count timely good and defective releases, `to` counts timeout holds, `nbytes` counts modeled serialized bytes, and `staged` counts decisions to start a partial group before command admission. The `median_ms` column is a per-block descriptive time and should not be averaged to estimate a pooled median. The supplied study statistics recompute class rates and cost from pooled counts under paired whole-block resampling.

A zero value of `command_bytes` in these outputs identifies the preconfigured local start path, with no initial message in the FIFO. The `8` and `32` values identify modeled initial commands with 0.25 ms path delay at 1,100 parts/s and deadlines of 10 and 20 ms. A queue-only charge comparison uses the charged queue row and an uncharged mix row. An equal-charge comparison selects the same positive command size for both scenarios. All arms charge admitted, serialized follow-up polls according to the original shared FIFO model.
