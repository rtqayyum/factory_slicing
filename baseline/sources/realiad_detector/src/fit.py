import itertools
import pandas as pd, numpy as np, joblib
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from paths import R, RAW, OUT

SPLITS = ["fit", "design", "cal", "test"]


def main():
    d = pd.read_csv(OUT / "views.csv.gz")
    dup = d.groupby("sha256").part.nunique()
    rem = set(d[d.sha256.isin(dup[dup > 1].index)].part)
    a = d[~d.part.isin(rem)].copy()
    a["idx"] = a.index
    parts = (
        a.groupby("part", sort=True)
        .first()[["product", "bad", "subtype", "timestamp"]]
        .reset_index()
    )
    rng = np.random.default_rng(29121)
    for _, g in parts.groupby(["product", "subtype"]):
        for split, indices in [
            ("random", rng.permutation(g.index)),
            ("time", g.sort_values(["timestamp", "part"]).index.to_numpy()),
        ]:
            sets = np.split(indices, [int(len(g) * k) for k in [0.4, 0.55, 0.75]])
            for name, j in zip(SPLITS, sets):
                parts.loc[j, split] = name
    parts.to_csv(OUT / "part_manifest.csv", index=False)
    X = np.load(RAW / "features.npy", mmap_mode="r")
    C = np.load(RAW / "corners.npy", mmap_mode="r")
    (R / "models").mkdir(exist_ok=True)
    audit = []
    preds = []

    def train(arg):
        split, p, v = arg
        g = a[(a["product"] == p) & (a.view == v)].merge(
            parts[["part", split]], on="part"
        )
        ids = g.idx.to_numpy()
        tr = g[split].eq("fit").to_numpy()
        labels = g.bad.to_numpy()
        for name in ["compact", "boost", "corner"]:
            mat = C if name == "corner" else X
            if name == "boost":
                model = HistGradientBoostingClassifier(
                    max_iter=100,
                    max_leaf_nodes=7,
                    max_bins=64,
                    l2_regularization=2,
                    early_stopping=False,
                    random_state=913,
                )
            elif name == "compact":
                model = ExtraTreesClassifier(
                    n_estimators=12,
                    max_depth=7,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    n_jobs=1,
                    random_state=913,
                )
            else:
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.1, random_state=913, max_iter=500),
                )
            model.fit(mat[ids[tr]], labels[tr])
            g[name] = model.predict_proba(mat[ids])[:, 1]
            if split == "random" and name == "boost":
                joblib.dump(model, R / f"models/{p}_{v}.pkl", compress=2)
        return (
            g[
                [
                    "part",
                    "product",
                    "bad",
                    "view",
                    "bytes",
                    "compact",
                    "boost",
                    "corner",
                    split,
                ]
            ]
            .rename(columns={split: "group"})
            .assign(split=split)
        )

    for split in ["random", "time"]:
        jobs = list(
            itertools.product([split], sorted(parts["product"].unique()), range(1, 6))
        )
        with ThreadPoolExecutor(5) as ex:
            for i, g in enumerate(ex.map(train, jobs)):
                preds.append(g)
                if i % 15 == 0:
                    print(split, i, len(jobs), flush=True)
        pd.concat(preds, ignore_index=True).to_csv(
            OUT / "predictions.csv.gz", index=False
        )
    print("omitted shared JPEG parts", len(rem))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
