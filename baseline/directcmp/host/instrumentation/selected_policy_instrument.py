"""Five TCP camera workers and a station, starting from stored 128-pixel JPEGs."""

import multiprocessing as mp, socket, select, struct, random, time, zipfile
import joblib, numpy as np, pandas as pd
from vision import R, RAW, OUT, features
from transport import mask

CMD = struct.Struct("!IB")
LEN = struct.Struct("!I")
FLAG = struct.Struct("!IB11x")


def recv(s, n):
    parts = bytearray()
    while len(parts) < n:
        b = s.recv(n - len(parts))
        if not b:
            raise EOFError
        parts.extend(b)
    return bytes(parts)


def risk(buf, model):
    f, _ = features(np.frombuffer(buf, "uint8"))
    return int(np.rint(255 * model.predict_proba(f[None])[0, 1]))


def worker(v, port, pan, cat):
    with zipfile.ZipFile(RAW / "views.zip") as z:
        images = [z.read(f"{idx}/{v}.jpg") for idx in pan.idx]
    models = {p: joblib.load(R / f"models/{p}_{v}.pkl") for p in cat}
    for p, m in models.items():
        risk(images[np.flatnonzero(pan["product"] == p)[0]], m)
    with socket.socket() as sock:
        sock.connect(("127.0.0.1", port))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(bytes([v]))
        while True:
            try:
                i, jpeg = CMD.unpack(recv(sock, CMD.size))
            except EOFError:
                return
            if i == 2**32 - 1:
                return
            buf = (
                images[i]
                if jpeg
                else FLAG.pack(i, risk(images[i], models[pan["product"].iat[i]]))
            )
            sock.sendall(LEN.pack(len(buf)) + buf)


def main():
    m = pd.read_csv(OUT / "manifest.csv.gz")
    pan = (
        m[m.random == "test"]
        .groupby(["product", "bad"], group_keys=False)
        .sample(n=4, random_state=611)
        .reset_index(drop=True)
    )
    cats = sorted(pan["product"].unique())
    sel = (
        pd.read_csv(OUT / "schedules.csv").query("split=='random'").set_index("product")
    )
    g = pd.read_csv(OUT / "predictions.csv.gz")
    g = g[(g["split"] == "random") & g.idx.isin(pan.idx)]
    q = np.rint(
        255
        * g.pivot(index="idx", columns="camera", values="boost").loc[pan.idx].to_numpy()
    ).astype(int)
    models = {
        (p, v): joblib.load(R / f"models/{p}_{v}.pkl") for p in cats for v in range(5)
    }
    rows = []
    ctx = mp.get_context("spawn")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(5)
        port = listener.getsockname()[1]
        listener.settimeout(120)
        workers = [
            ctx.Process(target=worker, args=(v, port, pan, cats)) for v in range(5)
        ]
        for w in workers:
            w.start()
        sockets = {}
        try:
            for _ in range(5):
                s, _ = listener.accept()
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sockets[recv(s, 1)[0]] = s
            jobs = [(i, k) for k in range(3) for i in range(len(pan))]
            rng = random.Random(9941)
            rng.shuffle(jobs)
            for i, rep in [(i, -1) for i in range(8)] + jobs:
                p = pan["product"].iat[i]
                cfg = sel.loc[p]
                t = int(cfg.cut)
                methods = ["eager", "timer", "feedback", "jpeg"]
                rng.shuffle(methods)
                for arm in methods:
                    bits = (
                        int(cfg[arm + "_mask"]) if arm in ["timer", "feedback"] else 31
                    )
                    f = (
                        float(
                            cfg[
                                "timer_fraction" if arm == "timer" else "feedback_timer"
                            ]
                        )
                        if bits != 31
                        else 0.0
                    )
                    first = set(np.flatnonzero(mask(bits)))
                    pending = set()
                    sent = 0
                    payload = 0
                    known = 0
                    lo = 0
                    gate_used = False
                    start = time.perf_counter_ns()

                    def dispatch(J):
                        nonlocal sent
                        for v in sorted(J):
                            sockets[v].sendall(CMD.pack(i, arm == "jpeg"))
                        pending.update(J)
                        sent += len(J)

                    dispatch(first)
                    opened = bits == 31
                    while pending or not opened:
                        now = (time.perf_counter_ns() - start) / 1e6
                        gate = 10 * (0.75 if f < 0 else f)
                        if not opened and (
                            now >= gate or (f < 0 and not pending) or now >= 10
                        ):
                            opened = True
                            if now < 10 and lo < t <= lo + 255 * (5 - known):
                                dispatch(set(range(5)) - first)
                                gate_used = True
                        if not pending and opened:
                            break
                        timeout = 5.0 if opened else max(0.0, (gate - now) / 1000)
                        readable, _, _ = select.select(
                            [sockets[v] for v in sorted(pending)], [], [], timeout
                        )
                        if opened and pending and not readable:
                            raise TimeoutError
                        for sock in readable:
                            v = next(j for j in pending if sockets[j] is sock)
                            n = LEN.unpack(recv(sock, 4))[0]
                            buf = recv(sock, n)
                            payload += n
                            if arm == "jpeg":
                                sc = risk(buf, models[p, v])
                            else:
                                ix, sc = FLAG.unpack(buf)
                                assert ix == i
                            end = time.perf_counter_ns()
                            assert sc == q[i, v]
                            pending.remove(v)
                            if end - start <= 10_000_000:
                                known += 1
                                lo += sc
                        if (
                            not pending
                            and not opened
                            and lo < t <= lo + 255 * (5 - known)
                            and f >= 0
                        ):
                            continue
                        if (
                            not pending
                            and not opened
                            and (lo >= t or lo + 255 * (5 - known) < t)
                        ):
                            opened = True
                    end = time.perf_counter_ns()
                    rel = lo + 255 * (5 - known) < t
                    ref = q[i].sum() < t
                    assert not rel or ref
                    if rep >= 0:
                        rows.append(
                            (
                                p,
                                int(pan.idx.iat[i]),
                                int(pan.bad.iat[i]),
                                rep,
                                arm,
                                sent,
                                int(gate_used),
                                payload,
                                known,
                                int(rel),
                                int(ref),
                                (end - start) / 1e6,
                            )
                        )
        finally:
            for sock in sockets.values():
                sock.close()
            for w in workers:
                w.join(timeout=6)
                if w.is_alive():
                    w.terminate()
    pd.DataFrame(
        rows,
        columns="product idx bad rep policy messages polls bytes received release reference drain_ms".split(),
    ).to_csv(OUT / "hardware.csv.gz", index=False)


if __name__ == "__main__":
    main()
