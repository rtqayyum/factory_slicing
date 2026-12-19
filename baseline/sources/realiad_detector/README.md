# Real-IAD score, runtime and camera-group derivation

This directory connects the original image-level experiment to the three frozen Real-IAD tables used by the scheduling replay. It covers all 15 products in the original subset. The numerical inputs are the original per-view predictions and the matched design-split host timing records. The baseline uses the random partition's boosted-tree scores and pooled sum cutoff of 615.

## Rebuild all three scheduling tables without images

Use Linux and Python 3.12. From this directory, use a fresh virtual environment with NumPy, pandas, SciPy and scikit-learn at the versions in `requirements.txt`. This command reads the deposited native records and uses the original scheduling functions shared with the MANTA study. Choose a new output directory.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python derive_tables.py \
  --output /tmp/realiad-scheduling-tables --verify-frozen
```

The command checks all values and row ordering against the deposited predictions (150,640 rows), runtime profiles (1,800 rows), and schedules (30 rows). Part IDs are assigned by sorting distinct source part paths, and source cameras C1–C5 map to indices 0–4. The adapter renames the native `time` split to `ordered` and carries the original `fit`, `design`, `cal` and `test` memberships. Timing profiles use the design records in which inference ran at the camera worker, adding inference and packing times in milliseconds. The source timing archive also retains the matched server-mode rows. The scheduling code derives product masks and timers on the design partition and the detector cutoff on the calibration partition.

## Rebuild the image-level scores

The source subset is the pinned 15-category Real-IAD image archive. Obtain image access under the benchmark provider's terms. The original archive member naming convention is `<root>/<product>/OK/…/<file>.jpg` for good parts and `<root>/<product>/NG/<subtype>/…/<file>.jpg` for defective parts. A five-view part comprises the five JPEGs in the same source folder. Filenames identify cameras with `_C1_` through `_C5_` followed by a numeric timestamp. The 15 products, source revision, expected size (8,471,640,672 bytes), and SHA-256 are recorded in [source.json](source.json). [Benchmark access and attribution](../../DATA_SOURCES.md).

Run the following from this directory. Point `REAL_IAD_IMAGE_ZIP` to your legally obtained source archive. The workspace may require several additional gigabytes for features, model files and results. The original scripts use the experiment's recorded OpenCV and scikit-learn versions.

```bash
python -m pip install -r requirements.txt
export REAL_IAD_WORK_DIR="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$REAL_IAD_WORK_DIR/input" "$REAL_IAD_WORK_DIR/results"
ln -s "$(realpath "$REAL_IAD_IMAGE_ZIP")" "$REAL_IAD_WORK_DIR/input/data.zip"
(cd "$REAL_IAD_WORK_DIR/input" && echo '89d8f29b2ab77b602f5b1afbaabf3ad7438e7b6b5600d23616e59f5c28430e1f  data.zip' | sha256sum -c -)
python src/features.py
python src/fit.py
python derive_tables.py --predictions "$REAL_IAD_WORK_DIR/results/predictions.csv.gz" \
  --output "$REAL_IAD_WORK_DIR/scheduling" --verify-frozen
```

The image pass retains parts with exactly one image per camera, checks for identical JPEG contents across distinct parts, and removes every part involved in such duplication before splitting. It decodes in grayscale, resizes to 128 × 128, and re-encodes at JPEG quality 75. The feature extractor calculates 768 texture and spatial features and eight corner features for a separate comparator. The fitting script creates both random and timestamp-ordered splits within product and subtype, using 40%, 15%, 20% and 25% partition boundaries with integer rounding. It fits a small extra-trees classifier, a histogram-gradient-boosted classifier, and a corner-feature classifier for every product and camera. The frozen model training generated 15,064 unique parts and 3,794 test parts in the random partition. The scheduler quantizes defect probabilities with `numpy.rint(255 * probability)`.

## Optional timing collection on another host

After fitting, `src/bench.py` can measure the new machine. It selects eight design parts per product, exercises cameras using paired score and JPEG transmissions through TCP loopback, and records three measured repetitions. From this directory and the same shell environment, run the following.

```bash
python src/bench.py server --port 39132 &
server_pid=$!
python src/bench.py client --port 39132 --profile-group design
wait "$server_pid"
python derive_tables.py --predictions "$REAL_IAD_WORK_DIR/results/predictions.csv.gz" \
  --timing "$REAL_IAD_WORK_DIR/results/timing_design.csv.gz" \
  --output "$REAL_IAD_WORK_DIR/new-host-scheduling"
```

New host profiles can change the selected camera groups. The measured 304-part MANTA-Tiny experiment reported in the paper has a separate design and record set under [directcmp/host](../../directcmp/host/README.md).

## Provenance and checks

The three image-study modules come from the original replication archive identified in [source.json](source.json). Only working-directory imports were adapted in `src/features.py` and `src/fit.py`; `src/bench.py` is unchanged. `derive_tables.py` reproduces the original format conversion and the schedule-selection calls in [transport.py](../manta_detector/src/transport.py). All rows in the three scheduling tables were reconstructed from the deposited native records. The model-fitting path was also exercised with synthetic features. A new full pixel-level fit requires the original raw archive and the recorded OpenCV build.
