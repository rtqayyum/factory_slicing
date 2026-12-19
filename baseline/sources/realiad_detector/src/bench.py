"""Two-process, matched-capture score/JPEG timing with a per-request station acknowledgment."""

import argparse, random, socket, struct, time, zipfile
import numpy as np, pandas as pd, joblib, cv2
from features import R, OUT, RAW, encode, features

H = struct.Struct("!BIBBH")
A = struct.Struct("!IB")
F = struct.Struct("!IB11x")


def recv(c, n):
    b = bytearray()
    while len(b) < n:
        part = c.recv(n - len(b))
        if not part:
            raise EOFError
        b += part
    return bytes(b)


def models():
    fs = sorted((R / "models").glob("*.pkl"))
    return {tuple(f.stem.rsplit("_", 1)): joblib.load(f) for f in fs}


def risk(b, m):
    f, _ = features(b)
    return int(np.rint(255 * m.predict_proba(f[None, :])[0, 1]))


def connect_station(port):
    deadline = time.monotonic() + 30
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=30)
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def main():
    par = argparse.ArgumentParser()
    par.add_argument("role", choices=["server", "client"])
    par.add_argument("--port", type=int, default=39132)
    par.add_argument("--profile-group", choices=["test", "design"], default="test")
    args = par.parse_args()
    mo = models()
    cats = sorted({p for p, v in mo})
    assert len(mo) == 75
    if args.role == "server":
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", args.port))
            s.listen()
            c, _ = s.accept()
            with c:
                c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                while True:
                    try:
                        mode, seq, p, v, l = H.unpack(recv(c, H.size))
                    except EOFError:
                        break
                    buf = recv(c, l)
                    if mode:
                        score = risk(np.frombuffer(buf, "uint8"), mo[cats[p], str(v)])
                    else:
                        sid, score = F.unpack(buf)
                        assert sid == seq
                    c.sendall(A.pack(seq, score))
        return
    parts = pd.read_csv(OUT / "part_manifest.csv")
    vws = pd.read_csv(OUT / "views.csv.gz")
    selected = (
        parts[parts.random == args.profile_group]
        .groupby("product", group_keys=False)
        .sample(n=8, random_state=676)
    )
    rec = vws[vws.part.isin(selected.part)].reset_index(drop=True)
    imgs = []
    with zipfile.ZipFile(RAW / "data.zip") as z:
        for f in rec.file:
            imgs.append(cv2.imdecode(np.frombuffer(z.read(f), "uint8"), 0))
    rng = random.Random(39121)
    pairs = list(
        zip(np.tile(np.arange(len(rec)), 3), np.repeat(np.arange(3), len(rec)))
    )
    rng.shuffle(pairs)
    rows = []
    seq = 0
    with connect_station(args.port) as c:
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for ix, rep in [(q, -1) for q in range(20)] + pairs:
            row = rec.iloc[ix]
            p = row["product"]
            v = int(row["view"])
            m = mo[p, str(v)]
            pi = cats.index(p)
            arms = [0, 1]
            rng.shuffle(arms)
            scores = []
            for arm in arms:
                seq += 1
                st = time.perf_counter_ns()
                b = encode(imgs[ix])
                en = time.perf_counter_ns()
                if arm:
                    payload = b.tobytes()
                    infer_time = 0
                    pack_time = 0
                else:
                    val = risk(b, m)
                    mi = time.perf_counter_ns()
                    payload = F.pack(seq, val)
                    pa = time.perf_counter_ns()
                    infer_time = (mi - en) / 1e6
                    pack_time = (pa - mi) / 1e6
                c.sendall(H.pack(arm, seq, pi, v, len(payload)) + payload)
                rid, score = A.unpack(recv(c, A.size))
                end = time.perf_counter_ns()
                assert rid == seq
                scores.append(score)
                if rep >= 0:
                    rows.append(
                        (
                            p,
                            row["part"],
                            v,
                            rep,
                            arm,
                            len(payload),
                            (en - st) / 1e6,
                            infer_time,
                            pack_time,
                            (end - st) / 1e6,
                        )
                    )
            assert scores[0] == scores[1]
    pd.DataFrame(
        rows,
        columns=[
            "product",
            "part",
            "view",
            "rep",
            "server",
            "bytes",
            "encode",
            "infer",
            "pack",
            "ack_ms",
        ],
    ).to_csv(
        OUT
        / ("timing.csv.gz" if args.profile_group == "test" else "timing_design.csv.gz"),
        index=False,
    )


if __name__ == "__main__":
    main()
