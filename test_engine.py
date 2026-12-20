import app
import pytest
import numpy as np
from engine import angle, features, align, extract
from fastapi.testclient import TestClient

client = TestClient(app.app)


def sample():
    p = np.random.default_rng(3).random((33, 3))
    p[:, 2] = 1
    return p


def seq(vals):
    return [
        dict(t=i, angles=[v] * 8, points=sample().tolist()) for i, v in enumerate(vals)
    ]


def test_right():
    assert angle(np.array([0, 1]), np.zeros(2), np.array([1, 0])) == 90


def test_scale():
    p = sample()
    a = features(p, 2)
    p[:, :2] = p[:, :2] * 0.4 + 0.1
    assert np.allclose(a, features(p, 2))


def test_mirror():
    p = sample()
    a = features(p, 1)
    p[:, 0] = 1 - p[:, 0]
    assert np.allclose(features(p, 1, True), [a[i ^ 1] for i in range(8)])


def test_missing():
    assert features([], 1) is None


def test_confidence():
    p = sample()
    p[:, 2] = 0.2
    assert features(p, 1) is None


def test_identical():
    assert all(p["gap"] == 0 for p in align(seq(range(4)), seq(range(4))))


def test_delay():
    path = align(seq(range(5)), seq([0, 0, 1, 2, 3, 4]))
    assert all(p["offset"] == 1 for p in path[1:])


def test_tempo():
    path = align(seq(range(3)), seq([0, 0, 1, 1, 2, 2]))
    assert len(path) == 6 and not sum(p["gap"] for p in path)


def test_changed():
    assert align(seq(range(3)), seq([0, 1, 12]))[-1]["gap"] == 10


def test_short():
    with pytest.raises(ValueError):
        align([], [])


def test_invalid(tmp_path):
    f = tmp_path / "bad.mp4"
    f.write_bytes(b"bad")
    with pytest.raises(ValueError):
        extract(f, 4)


def test_required():
    assert client.post("/compare").status_code == 422


def post(hz=4, data=b"0000ftypisom"):
    return client.post(
        "/compare",
        files={k: ("demo.mp4", data) for k in ["reference", "practice"]},
        data={"hz": hz},
    )


def test_bounds():
    assert post(55).status_code == 422


def test_header():
    assert post(data=b"bad").status_code == 415


def test_api(monkeypatch):
    monkeypatch.setattr(
        app,
        "extract",
        lambda *args: dict(
            sampled=3,
            usable=3,
            seconds=1,
            throughput=3,
            coverage=1,
            frames=seq(range(3)),
        ),
    )
    assert post().json()["path"][-1]["i"] == 2
