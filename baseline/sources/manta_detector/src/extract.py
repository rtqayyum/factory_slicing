from concurrent.futures import ThreadPoolExecutor
import re, hashlib, tarfile, zipfile
import cv2, numpy as np, pandas as pd
from vision import RAW, OUT, features, encode


def item(args):
    name, data = args
    a = cv2.imdecode(np.frombuffer(data, "uint8"), 0)
    if a is None or sorted(a.shape) != [256, 1280]:
        raise ValueError((name, None if a is None else a.shape))
    axis = int(a.shape[1] > a.shape[0])
    ims = np.split(a, 5, axis=axis)
    payload = [encode(v) for v in ims]
    fs, cs = zip(*(features(b) for b in payload))
    return (
        name,
        hashlib.sha256(data).hexdigest(),
        hashlib.sha256(b"".join(b.tobytes() for b in payload)).hexdigest(),
        fs,
        cs,
        payload,
    )


def main():
    rows = []
    fs = []
    cs = []
    n = 0
    with (
        zipfile.ZipFile(RAW / "views.zip", "w", compression=zipfile.ZIP_STORED) as dest,
        ThreadPoolExecutor(6) as workers,
    ):
        for file in sorted(RAW.glob("*.tar.gz")):
            print(file.name, flush=True)
            with tarfile.open(file, "r|gz") as archive:

                def entries():
                    for m in archive:
                        path = m.name.removeprefix("./").split("/")
                        if (
                            len(path) != 5
                            or path[2] not in ["test", "train"]
                            or not m.isfile()
                            or not path[-1].lower().endswith((".png", ".jpg", ".jpeg"))
                        ):
                            continue
                        yield "/".join(path), archive.extractfile(m).read()

                from itertools import islice

                stream = entries()
                while block := list(islice(stream, 40)):
                    for name, original, pixels, x, c, imgs in workers.map(item, block):
                        domain, prod, split, kind, fn = name.split("/")
                        code = int(re.search(r"(\d+)(?=\.\w+$)", fn)[0])
                        rows.append(
                            (
                                n,
                                domain,
                                prod,
                                split,
                                kind,
                                int(kind != "good"),
                                code,
                                name,
                                original,
                                pixels,
                                sum(len(b) for b in imgs),
                            )
                        )
                        fs.append(x)
                        cs.append(c)
                        for k, b in enumerate(imgs):
                            dest.writestr(f"{n}/{k}.jpg", b.tobytes())
                        n += 1
    df = pd.DataFrame(
        rows,
        columns=[
            "idx",
            "domain",
            "product",
            "publisher_split",
            "kind",
            "bad",
            "capture_number",
            "source",
            "original_hash",
            "pixel_hash",
            "bytes5",
        ],
    )
    df.to_csv(OUT / "inventory.csv.gz", index=False)
    np.save(RAW / "features.npy", np.asarray(fs, dtype="float32"))
    np.save(RAW / "corners.npy", np.asarray(cs, dtype="float32"))
    print("raw", len(df), df["product"].nunique(), flush=True)
    good = df.groupby("pixel_hash").bad.nunique()
    df = (
        df[df.pixel_hash.isin(good[good == 1].index)]
        .sort_values("source")
        .drop_duplicates("pixel_hash")
        .copy()
    )
    rng = np.random.default_rng(7813)
    for key, g in df.groupby(["product", "bad"]):
        for split, ids in [
            ("random", rng.permutation(g.index)),
            ("ordered", g.sort_values(["capture_number", "source"]).index),
        ]:
            for stage, segment in zip(
                ["fit", "design", "cal", "test"],
                np.split(np.array(ids), [int(len(g) * f) for f in [0.4, 0.55, 0.75]]),
            ):
                df.loc[segment, split] = stage
    df.sort_values("idx").to_csv(OUT / "manifest.csv.gz", index=False)
    print("eligible", len(df), "categories", df["product"].nunique(), flush=True)


if __name__ == "__main__":
    main()
