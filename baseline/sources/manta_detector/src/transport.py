"""Deadline-driven interrogation of five bounded camera scores with matched randomness."""

from itertools import combinations, product
import zipfile
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

PRIMARY = (2.0, 1.0, 0.02, 10.0)
METHODS = ["eager", "fixed_2_3", "feedback", "timer", "three", "partial_mean", "jpeg"]


def cutoff(s, e=0.05):
    s = np.sort(np.asarray(s))
    j = np.flatnonzero(binom.cdf(np.arange(len(s)), len(s), e) <= 0.05)
    return int(s[j[-1]]) if len(j) else 0


def stage(g, k):
    sub = g[g.stage == k]
    a = sub.pivot(index="idx", columns="camera", values="boost").sort_index()
    labels = (
        sub.drop_duplicates("idx")
        .set_index("idx")
        .loc[a.index, "bad"]
        .to_numpy()
        .astype(bool)
    )
    return a.index.to_numpy(), np.rint(a.to_numpy() * 255).astype("int32"), labels


def mask(bits):
    return np.array([(bits >> v) & 1 for v in range(5)], dtype=bool)


def cumsum_service(start, bytes_, rate, delay):
    order = np.argsort(start, axis=1, kind="stable")
    s = np.take_along_axis(start, order, axis=1)
    durations = (
        np.take_along_axis(np.broadcast_to(bytes_, start.shape), order, axis=1)
        * 0.008
        / rate
    )
    now = np.zeros(len(start))
    end = np.empty_like(s)
    for pos in range(5):
        now = np.maximum(now, s[:, pos]) + durations[:, pos]
        end[:, pos] = now + delay
    out = np.empty_like(end)
    np.put_along_axis(out, order, end, axis=1)
    return out


def bounds(q, seen, total=5):
    lo = (q * seen).sum(1)
    return lo, lo + 255 * (total - seen.sum(1))


def draws(seed, n, reps, profiles):
    rng = np.random.default_rng(seed)
    times = np.column_stack([rng.choice(v, reps * n) for v in profiles])
    return times, rng.random((reps * n, 5)), rng.random((reps * n, 1))


def run(
    q, byte, t, draws_, params, method, bits=31, fraction=0.5, t3=None, shock=False
):
    rate, rtt, loss, D = params
    ready, errors, common = draws_
    commonloss = loss * 0.5 if shock else 0.0
    good = (common >= commonloss) & (errors >= (loss - commonloss) / (1 - commonloss))
    n = len(q)
    all5 = np.ones(5, bool)
    first = mask(bits)
    # Ready times are measured JPEG-decode, feature and model times. Score payload is 16 bytes plus 37 headers.
    if method in ["eager", "three", "partial_mean", "jpeg"]:
        picked = first if method == "three" else all5
        raw = (byte + 37) if method == "jpeg" else 53.0
        start = np.where(
            picked, np.zeros_like(ready) if method == "jpeg" else ready, np.inf
        )
        arrival = cumsum_service(start, raw, rate, rtt)
        if method == "jpeg":
            # Single FIFO station scores successfully delivered JPEGs, in physical arrival order.
            order = np.argsort(arrival, axis=1, kind="stable")
            server = np.zeros(n)
            ix = np.arange(n)
            for k in range(5):
                j = order[:, k]
                use = good[ix, j]
                server = np.where(
                    use, np.maximum(server, arrival[ix, j]) + ready[ix, j], server
                )
                arrival[ix, j] = np.where(use, server, np.inf)
        seen = (arrival <= D) & good
        lo, hi = bounds(q, seen, int(picked.sum()))
        release = hi < (t3 if method == "three" else t)
        if method == "partial_mean":
            release = (seen.sum(1) > 0) & (5 * lo < t * seen.sum(1))
        count = np.full(n, picked.sum(), dtype=np.int32)
        poll = np.zeros(n, int)
        return release, count, poll
    s1 = np.where(first, ready, np.inf)
    a1 = cumsum_service(s1, 53.0, rate, rtt)
    if fraction < 0:
        # With an erased first reply, a fixed 0.75D timeout bounds waiting. Otherwise wait for group's last reply.
        last = np.where(first, a1, 0).max(1)
        gate = np.where(
            np.all(good | ~first, axis=1), np.minimum(last, 0.75 * D), 0.75 * D
        )
    else:
        gate = np.full(n, D * fraction)
    before = (a1 <= gate[:, None]) & good
    lo, hi = bounds(q, before)
    go = (lo < t) & (hi >= t) & (gate < D) & (~first).any()
    combined = np.where(
        first, ready, np.where(go[:, None], gate[:, None] + ready, np.inf)
    )
    afinal = cumsum_service(combined, 53.0, rate, rtt)
    accepted = (afinal <= D) & good
    release = bounds(q, accepted)[1] < t
    return release, first.sum() + go * (5 - first.sum()), go.astype(int)


def design(q, y, t, draw, params, allow_timer):
    eager = run(q, None, t, draw, params, "eager")[0][~y].mean()
    best = (5.0, -eager, 31, 0.0)
    for bits in range(1, 31):
        for f in [-1, 0.25, 0.5, 0.75] if allow_timer else [-1]:
            r, n, _ = run(q, None, t, draw, params, "two", bits, f)
            intact = r[~y].mean()
            if intact >= eager - 0.02 - 1e-12:
                cand = (n.mean(), -intact, bits, f)
                if cand < best:
                    best = cand
    return best[2:]


def best_three(g):
    _, q, y = stage(g, "design")
    choices = list(combinations(range(5), 3))
    win = max(choices, key=lambda j: roc_auc_score(y, q[:, j].sum(1)))
    return sum(1 << j for j in win)


def getbytes():
    from vision import OUT, RAW
    f = OUT / "payload.csv.gz"
    if not f.exists():
        with zipfile.ZipFile(RAW / "views.zip") as z:
            out = [(x.filename, x.file_size) for x in z.infolist()]
        d = pd.DataFrame(out, columns=["name", "bytes"])
        d[["idx", "camera"]] = d.name.str.extract(r"(\d+)/(\d+)").astype(int)
        d.drop(columns="name").to_csv(f, index=False)
    return pd.read_csv(f).pivot(index="idx", columns="camera", values="bytes")


def main():
    from vision import OUT
    scores = pd.read_csv(OUT / "predictions.csv.gz")
    tim = pd.read_csv(OUT / "runtime.csv.gz")
    byte = getbytes()
    rows = []
    parts = []
    schedules = []
    limits = []
    checks = []
    ranks = []
    for split, allg in scores.groupby("split"):
        by = dict(tuple(allg.groupby("product")))
        sel = {p: best_three(g) for p, g in by.items()}

        def pooled(k, three=False):
            pos = []
            for p, g in by.items():
                _, q, y = stage(g, k)
                pos.extend(q[y][:, mask(sel[p]) if three else np.ones(5, bool)].sum(1))
            return np.asarray(pos)

        cal = pooled("cal")
        td = cutoff(pooled("design"))
        t = cutoff(cal)
        t3 = cutoff(pooled("cal", True))
        for p, g in by.items():
            idx, q, y = stage(g, "test")
            _, qc, yc = stage(g, "cal")
            _, qd, yd = stage(g, "design")
            for m in ["boost", "compact", "corner"]:
                te = (
                    g[g.stage == "test"]
                    .pivot(index="idx", columns="camera", values=m)
                    .loc[idx]
                    .to_numpy()
                )
                ranks.append((split, p, m, roc_auc_score(y, te.mean(1))))
            for e in [0.01, 0.02, 0.05, 0.10]:
                for kind, t0 in [
                    ("local", cutoff(qc[yc].sum(1), e)),
                    ("pool", cutoff(cal, e)),
                ]:
                    rel = q.sum(1) < t0
                    limits.append(
                        (
                            split,
                            p,
                            kind,
                            e,
                            t0,
                            int(yc.sum()),
                            (~y).sum(),
                            y.sum(),
                            rel[~y].sum(),
                            rel[y].sum(),
                        )
                    )
            ref = q.sum(1) < t
            viol = 0
            for b in range(32):
                J = mask(b)
                ub = q[:, J].sum(1) + 255 * (5 - sum(J))
                viol += ((ub < t) & ~ref).sum()
            assert not viol
            checks.append((split, p, 32 * len(q), viol))
            profile = [
                tim[(tim["product"] == p) & (tim.camera == v)].ms.to_numpy()
                for v in range(5)
            ]
            seed = 7813 + sum(map(ord, p))
            dr = draws(seed, len(qd), 8, profile)
            vq = np.tile(qd, (8, 1))
            vy = np.tile(yd, 8)
            fb = design(vq, vy, td, dr, PRIMARY, False)
            timer = design(vq, vy, td, dr, PRIMARY, True)
            schedules.append((split, p, t, td, t3, *fb, *timer, sel[p]))
            reps = 16
            x = np.tile(q, (reps, 1))
            labels = np.tile(y, reps)
            truth = np.tile(ref, reps)
            sz = np.tile(byte.loc[idx].to_numpy(), (reps, 1))
            dr = draws(seed + 1009, len(idx), reps, profile)
            settings = [(PRIMARY, False)]
            if split == "random":
                settings = list(
                    dict.fromkeys(
                        settings
                        + [
                            (a, False)
                            for a in product(
                                [0.5, 2.0, 10.0],
                                [0.25, 1.0, 3.0],
                                [0.0, 0.02, 0.10],
                                [5.0, 10.0, 20.0],
                            )
                        ]
                        + [(PRIMARY, True)]
                    )
                )
            for pars, shock in settings:
                for method in METHODS:
                    bits, frac = {
                        "feedback": fb,
                        "timer": timer,
                        "three": (sel[p], 0.0),
                        "fixed_2_3": (3, -1.0),
                    }.get(method, (31, 0.0))
                    rel, n, pol = run(x, sz, t, dr, pars, method, bits, frac, t3, shock)
                    if method not in ["three", "partial_mean"]:
                        assert not (rel & ~truth).any()
                    rows.append(
                        (
                            split,
                            p,
                            *pars,
                            shock,
                            method,
                            len(x),
                            labels.sum(),
                            (~labels).sum(),
                            rel[~labels].sum(),
                            rel[labels].sum(),
                            n.sum(),
                            pol.sum(),
                            (rel & ~truth).sum(),
                            (
                                (sz + 37).sum(1).sum()
                                if method == "jpeg"
                                else 53 * n.sum()
                            ),
                        )
                    )
                    if pars == PRIMARY and not shock:
                        parts.append(
                            pd.DataFrame(
                                dict(
                                    split=split,
                                    product=p,
                                    idx=idx,
                                    bad=y,
                                    policy=method,
                                    reference=ref,
                                    release=rel.reshape(reps, -1).mean(0),
                                    messages=n.reshape(reps, -1).mean(0),
                                    poll=pol.reshape(reps, -1).mean(0),
                                )
                            )
                        )
            print(split, p, flush=True)
    csv = lambda rows, cols, file: pd.DataFrame(rows, columns=cols.split()).to_csv(
        OUT / file, index=False
    )
    csv(
        rows,
        "split product rate delay loss deadline shock policy trials defective intact good_release escape messages extra_polls new_release charged_response_bytes",
        "transport.csv.gz",
    )
    csv(
        schedules,
        "split product cut design_cut three_cut feedback_mask feedback_timer timer_mask timer_fraction three_mask",
        "schedules.csv",
    )
    csv(
        limits,
        "split product mode eps threshold ncal_bad good bad release escape",
        "limits.csv",
    )
    csv(checks, "split product masks violations", "audit.csv")
    csv(ranks, "split product model auc", "ranking.csv")
    pd.concat(parts).to_csv(OUT / "decisions.csv.gz", index=False)


if __name__ == "__main__":
    main()
