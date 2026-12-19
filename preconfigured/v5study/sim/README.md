# Replay engine for the preassigned-schedule experiment

The C++ FIFO implementation is the V3 dispatch implementation, unchanged. It accepts a per-part first-camera mask and follow-up timer on each of its two branches. For preassigned reporting, the Python adapter materializes a product's staged mask/timer or the all-five mask for each arrival, then supplies that vector with the feedback switch disabled. Consequently the feedback and preassigned policies share event ordering, camera compute times, dispatch admission, poll handling, report erasures, link service and deadline logic. Each policy still generates its own queue.

A local start uses `command=None`. A remote start uses `command=(bytes, one_way_ms)` and may expire before serialization. The per-arrival `staged` flag is the selected non-full group before command admission. Warm-up arrivals are included in the output. The caller discards them when scoring.

Build dependencies are Python 3, NumPy and a C++17 compiler. The optional consistency check additionally uses pandas, SciPy, and the V2 and V3 archive inputs. Rebuild and run:

```sh
python sim/validate_sim.py --v2 path/to/revision_v2 --v3 path/to/revision_v3
```

The check compares all archived V3 dispatch counts and medians, then tests event-by-event equivalence on common workloads. For one internal identity check only, it plays back the exact branch choices previously made on that same trace. Such same-trace branch playback does not count as a deployable comparator. The study's experimental preassigned controls use independent sequences as described in the manuscript and experiment code.
