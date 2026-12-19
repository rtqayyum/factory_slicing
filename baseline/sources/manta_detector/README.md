# MANTA image-to-score preparation

The scheduling paper reproduces directly from the deposited frozen records. This directory also retains the training pipeline that generated the MANTA scores. It reads the five views in their original order, resizes each view, extracts local texture features and fits product-specific classifiers. The random-split gradient-boosted score is the score used in the head-to-head scheduling study.

To rerun the upstream pipeline on Linux, work in this directory.

```sh
python -m pip install -r requirements.txt
mkdir -p results input
python src/acquire.py
python src/extract.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/train.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/transport.py
```

The optional acquisition downloads the five public domain archives listed in `design/figshare.json` (about 10 GB of compressed imagery) and verifies their publisher-provided MD5 values. Allow additional storage for extracted views, features and fitted models. Benchmark timing files are measurements on the machine used to run them. Replacing the archived profiles changes the scheduling workload. The release check runs the frozen scheduling comparison offline. The optional image acquisition and detector fit have a separate setup and runtime.

Real-IAD contributes the archived scores, labels, timing profiles and schedules in `../derived/Real-IAD/`. The primary scheduling analysis consumes the frozen predictions from both cohorts. Raw-image procurement information and applicable data licenses are in [DATA_SOURCES.md](../../DATA_SOURCES.md).
