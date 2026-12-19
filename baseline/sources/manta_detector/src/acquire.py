"""Fetch the five published MANTA-Tiny archives in verifiable byte ranges."""

import concurrent.futures, hashlib, json, os, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fetch(meta):
    folder = ROOT / "input"
    folder.mkdir(exist_ok=True)
    dest = folder / meta["name"]
    if dest.exists():
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() == meta["computed_md5"]:
                return
    size = meta["size"]
    chunk = 8 * 1024**2
    temp = dest.with_suffix(".partial")
    temp.touch()
    with temp.open("r+b") as stream:
        stream.truncate(size)

        def block(a):
            b = min(size, a + chunk) - 1
            if (
                hasattr(os, "SEEK_HOLE")
                and os.lseek(stream.fileno(), a, os.SEEK_HOLE) > b
            ):
                return
            for n in range(6):
                try:
                    url = f"https://ndownloader.figshare.com/files/{meta['id']}?range={a}-{b}&try={n}"
                    req = urllib.request.Request(
                        url, headers={"Range": f"bytes={a}-{b}"}
                    )
                    with urllib.request.urlopen(req, timeout=65) as r:
                        if r.headers.get("Content-Range") != f"bytes {a}-{b}/{size}":
                            raise ValueError((r.status, r.headers.get("Content-Range")))
                        data = r.read(b - a + 2)
                    if len(data) != b - a + 1:
                        raise IOError("incomplete range")
                    if os.pwrite(stream.fileno(), data, a) != len(data):
                        raise IOError("short write")
                    return
                except Exception as exc:
                    if n == 5:
                        raise
                    if a == 0:
                        print(meta["name"], "retry", n, str(exc), flush=True)
                    time.sleep(1 + n)

        with concurrent.futures.ThreadPoolExecutor(8) as e:
            for _ in e.map(block, range(0, size, chunk)):
                pass
    with temp.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != meta["computed_md5"]:
            raise IOError("source digest mismatch")
    temp.replace(dest)
    print("verified", dest, flush=True)


if __name__ == "__main__":
    metadata = json.loads((ROOT / "design/figshare.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(5) as e:
        list(e.map(fetch, [f for f in metadata["files"] if f["name"].endswith(".gz")]))
