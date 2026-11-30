"""Serve Doodlebud and classify upright browser handwriting."""
from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from profiles import init_database, record_attempt, require_child_profile, router

ROOT = Path(__file__).resolve().parent
LETTERS = "abcdefghijklmnopqrstuvwxyz"
MAX_BYTES = 256 * 1024


def canvas_input(drawing: Image.Image) -> np.ndarray:
    """Return upright light ink on black, in Keras channels-last format."""
    rgba = drawing.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    ink = ImageOps.invert(Image.alpha_composite(white, rgba).convert("L"))
    bounds = ink.point(lambda pixel: 255 if pixel > 16 else 0).getbbox()
    if bounds is None:
        raise HTTPException(422, "Draw a letter first.")

    stroke = ink.crop(bounds)
    scale = 20 / max(stroke.size)
    stroke = stroke.resize(
        tuple(max(1, round(dimension * scale)) for dimension in stroke.size),
        Image.Resampling.LANCZOS,
    )
    frame = Image.new("L", (28, 28))
    frame.paste(stroke, ((28 - stroke.width) // 2, (28 - stroke.height) // 2))
    return np.asarray(frame, dtype=np.float32)[None, ..., None] / 255


@asynccontextmanager
async def lifespan(app: FastAPI):
    from tensorflow.keras.models import load_model

    init_database()
    checkpoint = ROOT / "letterbloom_cnn.keras"
    if not checkpoint.is_file():
        raise RuntimeError("Place letterbloom_cnn.keras next to app.py.")
    model = load_model(checkpoint, compile=False)
    if model.input_shape != (None, 28, 28, 1) or model.output_shape != (None, 26):
        raise RuntimeError("Expected a 28 × 28 grayscale input and 26 letter scores.")
    cutoff = float(os.environ.get("DOODLEBUD_SCORE_CUTOFF", "0.60"))
    if not 0 < cutoff <= 1:
        raise RuntimeError("DOODLEBUD_SCORE_CUTOFF must be in (0, 1].")
    app.state.model = model
    app.state.cutoff = cutoff
    model(np.zeros((1, 28, 28, 1), dtype=np.float32), training=False)
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(router)
app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")
app.mount("/voice", StaticFiles(directory=ROOT / "voice"), name="voice")


@app.get("/")
@app.get("/login", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/bud.png", include_in_schema=False)
def mascot():
    return FileResponse(ROOT / "bud.png")


@app.post("/predict")
def predict(
    request: Request, image: Annotated[UploadFile, File()], target: Annotated[str, Form()],
    profile_id: Annotated[int, Form()],
    activity: Annotated[Literal["practice", "quiz"], Form()] = "practice",
):
    child_id = require_child_profile(request, profile_id)
    if len(target) != 1 or target not in LETTERS:
        raise HTTPException(422, "Choose a single lowercase letter from a to z.")
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The drawing is too large.")
    try:
        with Image.open(BytesIO(data), formats=["PNG"]) as drawing:
            if max(drawing.size) > 512:
                raise HTTPException(413, "Use a drawing up to 512 × 512 pixels.")
            inputs = canvas_input(drawing)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise HTTPException(400, "The drawing must be a valid PNG.") from exc

    scores = np.asarray(request.app.state.model(inputs, training=False))[0]
    index = int(np.argmax(scores))
    score = float(scores[index])
    letter = LETTERS[index]
    outcome = "unsure" if score < request.app.state.cutoff else "match" if letter == target else "try_again"
    record_attempt(child_id, target, outcome, activity)
    if outcome == "unsure":
        return {"predicted_letter": None, "score": score, "status": "unsure",
                "message": "I’m not sure what letter this is."}
    if outcome == "match":
        return {"predicted_letter": letter, "score": score, "status": "match",
                "message": f"I read this as {letter}."}
    if target in ("b", "d"):
        side = "right" if target == "b" else "left"
        hint = f"For {target}, the round part goes on the {side}."
    else:
        hint = f"Watch how {target} is formed, then try it again."
    return {"predicted_letter": letter, "score": score, "status": "try_again",
            "message": f"I read this as {letter}. {hint}"}
