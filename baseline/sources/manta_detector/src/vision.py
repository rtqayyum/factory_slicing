from pathlib import Path

import numpy as np, cv2

import os

R = Path(os.environ.get("INSPECTION_STUDY_ROOT", Path(__file__).resolve().parents[1]))
OUT = R / "results"
RAW = R / "input"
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
