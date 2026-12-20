from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import FastAPI, UploadFile, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from engine import extract, align


class Frame(BaseModel):
    t: float
    points: list[list[float]]
    angles: list[float | None]


class Clip(BaseModel):
    sampled: int
    usable: int
    seconds: float
    throughput: float
    coverage: float
    frames: list[Frame]


class Pair(BaseModel):
    i: int
    j: int
    gap: float
    joint: int
    offset: float


class Review(BaseModel):
    reference: Clip
    practice: Clip
    path: list[Pair]


app = FastAPI()


def save(file, target):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".mp4", ".mov", ".webm"):
        raise HTTPException(415, "Choose MP4, MOV or WebM.")
    if file.size is None or file.size > 64 * 1024**2:
        raise HTTPException(413, "Each clip must be under 64 MiB.")
    header = file.file.read(12)
    if header[4:8] != b"ftyp" and header[:4] != bytes.fromhex("1a45dfa3"):
        raise HTTPException(415, "Unrecognized container.")
    with target.open("wb") as out:
        out.write(header)
        while chunk := file.file.read(1024**2):
            out.write(chunk)


@app.post("/compare")
def compare(
    reference: UploadFile,
    practice: UploadFile,
    hz: int = Form(6, ge=2, le=8),
    mirror: bool = Form(False),
) -> Review:
    with TemporaryDirectory() as directory:
        a, b = Path(directory) / "a", Path(directory) / "b"
        save(reference, a)
        save(practice, b)
        try:
            x, y = extract(a, hz), extract(b, hz, mirror)
            return Review(reference=x, practice=y, path=align(x["frames"], y["frames"]))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                500, "Unable to analyze. Check pose.task and video codecs."
            ) from exc


if Path("dist").exists():
    app.mount("/", StaticFiles(directory="dist", html=True))
