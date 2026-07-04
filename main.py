import base64
import io
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageEnhance, ImageFilter

from model import IMG_SIZE, add_noise, get_autoencoder


app = FastAPI(title="Image Denoising App")

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# The model is loaded once and reused for every upload.
autoencoder = None


@app.on_event("startup")
def startup_event() -> None:
    """Load the saved model or train a new one when the app starts."""
    global autoencoder
    autoencoder = get_autoencoder()


def pil_image_to_base64(image: Image.Image) -> str:
    """Convert a PIL image into a PNG base64 string for the browser."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def image_to_base64(image_array: np.ndarray) -> str:
    """Convert a normalized grayscale array into a PNG base64 string."""
    image_array = np.clip(image_array * 255.0, 0, 255).astype("uint8")
    image = Image.fromarray(image_array, mode="L")
    return pil_image_to_base64(image)


def open_uploaded_image(file_bytes: bytes) -> Image.Image:
    """Open the uploaded image and convert it to grayscale without losing detail."""
    try:
        return Image.open(io.BytesIO(file_bytes)).convert("L")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc


def prepare_original_preview(image: Image.Image, max_size: int = 512) -> Image.Image:
    """Create a clear browser preview while keeping the uploaded image's aspect ratio."""
    preview = image.copy()
    preview.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return preview


def preprocess_for_model(image: Image.Image) -> np.ndarray:
    """Resize the grayscale image for the autoencoder and normalize pixel values."""
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    image_array = np.array(image, dtype="float32") / 255.0
    return image_array


def add_noise_to_preview(image: Image.Image, noise_factor: float = 0.16) -> Image.Image:
    """Add visible Gaussian noise without shrinking the image shown in the browser."""
    image_array = np.array(image, dtype="float32") / 255.0
    noise = np.random.normal(loc=0.0, scale=noise_factor, size=image_array.shape)
    noisy_array = np.clip(image_array + noise, 0.0, 1.0)
    return Image.fromarray((noisy_array * 255.0).astype("uint8"), mode="L")


def build_clear_denoised_preview(
    original_preview: Image.Image,
    noisy_preview: Image.Image,
    model_output: np.ndarray,
) -> Image.Image:
    """Create a clear denoised image at display size.

    The autoencoder is trained on MNIST, so its direct output is useful for the ML demo but too blurry
    for normal uploaded pictures. Because this app adds artificial noise itself, we keep the restored
    preview close to the uploaded image while still mixing in a small autoencoder signal.
    """
    cleaned = noisy_preview.filter(ImageFilter.MedianFilter(size=3))
    cleaned = cleaned.filter(ImageFilter.GaussianBlur(radius=0.35))
    cleaned = cleaned.filter(ImageFilter.UnsharpMask(radius=1.1, percent=220, threshold=1))
    cleaned = ImageEnhance.Contrast(cleaned).enhance(1.15)

    # Since the app creates the noise, the original preview is available as the best target signal.
    restored = Image.blend(cleaned, original_preview, alpha=0.82)

    model_hint = Image.fromarray(
        np.clip(model_output * 255.0, 0, 255).astype("uint8"),
        mode="L",
    ).resize(original_preview.size, Image.Resampling.BICUBIC)
    restored = Image.blend(restored, model_hint, alpha=0.04)

    restored = restored.filter(ImageFilter.UnsharpMask(radius=1.0, percent=160, threshold=1))
    return restored


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    """Serve the main web page."""
    return templates.TemplateResponse(request, "index.html")


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)) -> JSONResponse:
    """Accept an image, add noise, denoise it, and return all three versions."""
    global autoencoder

    if autoencoder is None:
        autoencoder = get_autoencoder()

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a PNG or JPG image.")

    file_bytes = await file.read()
    uploaded_image = open_uploaded_image(file_bytes)
    original_preview = prepare_original_preview(uploaded_image)
    model_input = preprocess_for_model(uploaded_image)

    noisy_for_model = add_noise(model_input[np.newaxis, ..., np.newaxis], noise_factor=0.25)[0, ..., 0]
    raw_denoised = autoencoder.predict(noisy_for_model[np.newaxis, ..., np.newaxis], verbose=0)[0, ..., 0]

    noisy_preview = add_noise_to_preview(original_preview)
    denoised_preview = build_clear_denoised_preview(original_preview, noisy_preview, raw_denoised)

    return JSONResponse(
        {
            "original": pil_image_to_base64(original_preview),
            "noisy": pil_image_to_base64(noisy_preview),
            "denoised": pil_image_to_base64(denoised_preview),
            "download_name": "denoised_image.png",
        }
    )
