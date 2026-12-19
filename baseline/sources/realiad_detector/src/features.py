import zipfile, re, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2

from paths import R, OUT, RAW
cv2.setNumThreads(1)


def encode(a):
    im = cv2.resize(a, (128, 128), interpolation=cv2.INTER_AREA)
    ok, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 75])
    assert ok
    return b


def features(b):
    im = cv2.imdecode(b, cv2.IMREAD_GRAYSCALE)
    x = im.astype("float32") / 255
    dx = cv2.Sobel(x, -1, 1, 0)
    dy = cv2.Sobel(x, -1, 0, 1)
    maps = [
        x,
        np.hypot(dx, dy),
        np.abs(x - cv2.GaussianBlur(x, (0, 0), 1.5)),
        np.abs(x - cv2.GaussianBlur(x, (0, 0), 5)),
    ]
    # Local spatial statistics and extreme responses capture texture and localized damage.
    out = []
    for v in maps:
        q = v.reshape(8, 16, 8, 16)
        out.extend(
            [
                q.mean(axis=(1, 3)).ravel(),
                q.std(axis=(1, 3)).ravel(),
                q.max(axis=(1, 3)).ravel(),
            ]
        )
    return np.concatenate(out), np.array(
        [[v.mean(), v.std()] for v in [x[:8, :8], x[-8:, :8], x[:8, -8:], x[-8:, -8:]]]
    ).ravel()


def main():
    z = zipfile.ZipFile(RAW / "data.zip")
    entries = sorted(f for f in z.namelist() if f.lower().endswith(".jpg"))
    rows = []
    for f in entries:
        p = f.split("/")
        m = re.search(r"_C([1-5])_(\d+)", p[-1])
        assert m, f
        rows.append(
            (
                f,
                p[1],
                "/".join(p[1:-1]),
                p[3] if p[2] == "NG" else "OK",
                int(p[2] == "NG"),
                int(m[1]),
                m[2],
            )
        )
    d = pd.DataFrame(
        rows, columns=["file", "product", "part", "subtype", "bad", "view", "timestamp"]
    )
    g = d.groupby("part").view.agg(["size", "nunique"])
    ok = g[(g["size"] == 5) & (g["nunique"] == 5)].index
    d = d[d.part.isin(ok)].sort_values(["part", "view"]).reset_index(drop=True)
    d["source_jpeg_bytes"] = [z.getinfo(f).file_size for f in d.file]
    # Read compressed inputs sequentially in bounded batches; only image processing is concurrent.
    feats = np.lib.format.open_memmap(
        RAW / "features.npy", mode="w+", shape=(len(d), 768), dtype="float32"
    )
    corners = np.empty((len(d), 8), np.float32)
    sz = []
    hashes = []

    def worker(data):
        a = cv2.imdecode(np.frombuffer(data, "uint8"), cv2.IMREAD_GRAYSCALE)
        b = encode(a)
        f, c = features(b)
        return f, c, len(b), hashlib.sha256(data).hexdigest()

    with ThreadPoolExecutor(7) as pool:
        for i in range(0, len(d), 256):
            for j, (f, c, b, h) in enumerate(
                pool.map(worker, [z.read(n) for n in d.file.iloc[i : i + 256]])
            ):
                feats[i + j] = f
                corners[i + j] = c
                sz.append(b)
                hashes.append(h)
            if i % 8192 == 0:
                print("views", i, len(d), flush=True)
    d["bytes"] = sz
    d["sha256"] = hashes
    d.to_csv(OUT / "views.csv.gz", index=False)
    np.save(RAW / "corners.npy", corners)
    print("complete", len(d), len(entries), len(g), len(ok))


if __name__ == "__main__":
    main()
