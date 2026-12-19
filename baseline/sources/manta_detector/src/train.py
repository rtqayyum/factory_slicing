from concurrent.futures import ThreadPoolExecutor
import time, zipfile, joblib
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from vision import RAW, OUT, R, features


def main():
    d = pd.read_csv(OUT / "manifest.csv.gz")
    x = np.load(RAW / "features.npy", mmap_mode="r")
    corner = np.load(RAW / "corners.npy", mmap_mode="r")
    (R / "models").mkdir(exist_ok=True)
    jobs = [
        (s, p, v)
        for s in ["random", "ordered"]
        for p in sorted(d["product"].unique())
        for v in range(5)
    ]

    def train(job):
        s, p, v = job
        g = d[d["product"] == p]
        idx = g.idx.to_numpy()
        mask = g[s].eq("fit").to_numpy()
        bad = g.bad.to_numpy()
        row = (
            g[["idx", "domain", "product", "bad", s]]
            .rename(columns={s: "stage"})
            .copy()
        )
        row["split"] = s
        row["camera"] = v
        for name, model, mat in [
            (
                "boost",
                HistGradientBoostingClassifier(
                    max_iter=100,
                    max_leaf_nodes=7,
                    max_bins=64,
                    l2_regularization=2,
                    early_stopping=False,
                    random_state=913,
                ),
                x,
            ),
            (
                "compact",
                ExtraTreesClassifier(
                    n_estimators=12,
                    max_depth=7,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    n_jobs=1,
                    random_state=913,
                ),
                x,
            ),
            (
                "corner",
                make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.1, max_iter=500)
                ),
                corner,
            ),
        ]:
            model.fit(mat[idx[mask], v], bad[mask])
            row[name] = model.predict_proba(mat[idx, v])[:, 1]
            if name == "boost" and s == "random":
                joblib.dump(model, R / f"models/{p}_{v}.pkl", compress=3)
        return row

    with ThreadPoolExecutor(4) as ex:
        rows = []
        for i, g in enumerate(ex.map(train, jobs)):
            rows.append(g)
            if i % 50 == 0:
                print(i, flush=True)
    pd.concat(rows).to_csv(OUT / "predictions.csv.gz", index=False)
    benchmark(d)


def benchmark(d):
    timings = []
    rng = np.random.default_rng(8301)
    with zipfile.ZipFile(RAW / "views.zip") as z:
        for p, g in d[d.random == "design"].groupby("product"):
            ids = rng.choice(g.idx, size=min(16, len(g)), replace=False)
            for v in range(5):
                model = joblib.load(R / f"models/{p}_{v}.pkl")
                for idx in ids:
                    b = np.frombuffer(z.read(f"{idx}/{v}.jpg"), "uint8")
                    start = time.perf_counter_ns()
                    f, _ = features(b)
                    prob = model.predict_proba(f[None])[0, 1]
                    end = time.perf_counter_ns()
                    timings.append((p, v, idx, len(b), (end - start) / 1e6, prob))
    pd.DataFrame(
        timings, columns=["product", "camera", "idx", "bytes", "ms", "score"]
    ).to_csv(OUT / "runtime.csv.gz", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
