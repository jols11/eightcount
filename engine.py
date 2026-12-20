import time
import numpy as np
import cv2

JOINTS = [
    (11, 13, 15),
    (12, 14, 16),
    (13, 11, 23),
    (14, 12, 24),
    (11, 23, 25),
    (12, 24, 26),
    (23, 25, 27),
    (24, 26, 28),
]


def angle(a, b, c):
    u, v = a - b, c - b
    scale = np.linalg.norm(u) * np.linalg.norm(v)
    if scale < 1e-8:
        return None
    return float(np.degrees(np.arccos(np.clip(u @ v / scale, -1, 1))))


def features(points, aspect, mirror=False):
    p = np.array(points)
    if p.shape != (33, 3) or not np.isfinite(p).all():
        return None
    xy = p[:, :2] * [aspect, 1]
    values = [
        angle(*xy[list(ids)]) if min(p[list(ids), 2]) >= 0.5 else None for ids in JOINTS
    ]
    if sum(x is not None for x in values) < 4:
        return None
    return [values[i ^ 1] for i in range(8)] if mirror else values


def extract(path, hz, mirror=False):
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    frames = []
    count = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not (
            1 <= fps <= 120 and 0 < w * h <= 4096 * 2160 and 1 <= n <= 90 * fps + 1
        ):
            raise ValueError("Use a readable video up to 90 seconds, 4K and 120 fps.")
        import mediapipe as mp

        vision = mp.tasks.vision
        settings = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path="pose.task"),
            running_mode=vision.RunningMode.VIDEO,
        )
        with vision.PoseLandmarker.create_from_options(settings) as model:
            i = 0
            while cap.grab():
                t = i / fps
                i += 1
                if t > 90:
                    raise ValueError("Clip exceeds 90 seconds.")
                if t + 1e-6 < count / hz:
                    continue
                count += 1
                ok, img = cap.retrieve()
                if not ok:
                    continue
                if max(img.shape[:2]) > 960:
                    ratio = 960 / max(img.shape[:2])
                    img = cv2.resize(img, None, fx=ratio, fy=ratio)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                )
                poses = model.detect_for_video(image, round(t * 1000)).pose_landmarks
                if not poses:
                    continue
                points = [[p.x, p.y, min(p.visibility, p.presence)] for p in poses[0]]
                a = features(points, img.shape[1] / img.shape[0], mirror)
                if a:
                    frames.append(dict(t=t, points=points, angles=a))
    finally:
        cap.release()
    elapsed = time.perf_counter() - start
    return dict(
        sampled=count,
        usable=len(frames),
        seconds=elapsed,
        throughput=count / elapsed,
        coverage=len(frames) / max(count, 1),
        frames=frames,
    )


def align(a, b):
    n, m = len(a), len(b)
    if min(n, m) < 3:
        raise ValueError(
            "Need at least three clear poses per clip. Try better lighting and a full-body view."
        )
    x, y = [np.array([p["angles"] for p in frames], dtype=float) for frames in (a, b)]
    costs = np.full((n + 1, m + 1), np.inf)
    prev = np.zeros((n + 1, m + 1), dtype=np.uint8)
    costs[0, 0] = 0
    for i in range(1, n + 1):
        delta = np.abs(x[i - 1] - y)
        valid = np.isfinite(delta).sum(axis=1)
        errors = np.nansum(delta, axis=1) / np.maximum(valid, 1)
        for j in range(1, m + 1):
            if valid[j - 1] < 2:
                continue
            options = (costs[i - 1, j - 1], costs[i - 1, j], costs[i, j - 1])
            best = min(options)
            costs[i, j] = errors[j - 1] + best
            prev[i, j] = options.index(best)
    if not np.isfinite(costs[n, m]):
        raise ValueError("Too few overlapping joints. Keep the same limbs visible.")
    path = []
    i, j = n, m
    while i and j:
        delta = np.abs(x[i - 1] - y[j - 1])
        path.append(
            dict(
                i=i - 1,
                j=j - 1,
                gap=float(np.nanmean(delta)),
                joint=int(np.nanargmax(delta)),
                offset=b[j - 1]["t"] - a[i - 1]["t"],
            )
        )
        step = prev[i, j]
        i -= step != 2
        j -= step != 1
    return path[::-1]
