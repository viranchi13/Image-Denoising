from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin

# Register Pillow's JPEG writer because the PDF exporter uses it internally.
_ = JpegImagePlugin


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "Image_Denoising_Project_Explanation.pdf"

PAGE_WIDTH = 1240
PAGE_HEIGHT = 1754
MARGIN = 90
LINE_GAP = 12


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """Load a Windows font, with a safe fallback if the font is missing."""
    font_path = Path("C:/Windows/Fonts") / name
    if font_path.exists():
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


TITLE_FONT = load_font("arialbd.ttf", 46)
SUBTITLE_FONT = load_font("arial.ttf", 24)
HEADING_FONT = load_font("arialbd.ttf", 30)
BODY_FONT = load_font("arial.ttf", 23)
SMALL_FONT = load_font("arial.ttf", 20)


def draw_wrapped_text(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, font, fill, width: int) -> int:
    """Draw wrapped text and return the next y position."""
    avg_char_width = max(draw.textlength("abcdefghijklmnopqrstuvwxyz", font=font) / 26, 1)
    max_chars = max(int(width / avg_char_width), 20)

    for paragraph in text.split("\n"):
        if not paragraph.strip():
            y += int(font.size * 0.7)
            continue

        lines = wrap(paragraph, width=max_chars)
        for line in lines:
            draw.text((x, y), line, font=font, fill=fill)
            y += font.size + LINE_GAP
    return y


def draw_section(draw: ImageDraw.ImageDraw, title: str, body: str, y: int, accent=(37, 99, 235)) -> int:
    """Draw one document section."""
    draw.rounded_rectangle(
        (MARGIN, y, MARGIN + 16, y + 38),
        radius=8,
        fill=accent,
    )
    draw.text((MARGIN + 28, y), title, font=HEADING_FONT, fill=(17, 24, 39))
    y += 50
    y = draw_wrapped_text(
        draw,
        body,
        MARGIN,
        y,
        BODY_FONT,
        fill=(55, 65, 81),
        width=PAGE_WIDTH - (2 * MARGIN),
    )
    return y + 28


def draw_bullets(draw: ImageDraw.ImageDraw, title: str, bullets: list[str], y: int) -> int:
    """Draw a heading followed by simple bullet points."""
    y = draw_section(draw, title, "", y)
    y -= 24
    for bullet in bullets:
        draw.ellipse((MARGIN + 5, y + 10, MARGIN + 15, y + 20), fill=(37, 99, 235))
        y = draw_wrapped_text(
            draw,
            bullet,
            MARGIN + 30,
            y,
            BODY_FONT,
            fill=(55, 65, 81),
            width=PAGE_WIDTH - (2 * MARGIN) - 30,
        )
        y += 6
    return y + 20


def draw_footer(draw: ImageDraw.ImageDraw, page_number: int) -> None:
    """Draw a small page footer."""
    footer = f"Image Denoising Web Application | Page {page_number}"
    draw.text((MARGIN, PAGE_HEIGHT - 70), footer, font=SMALL_FONT, fill=(107, 114, 128))


def create_page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Create a white A4-like page."""
    page = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), "white")
    draw = ImageDraw.Draw(page)
    return page, draw


def build_pdf() -> None:
    pages = []

    page1, draw = create_page()
    draw.rectangle((0, 0, PAGE_WIDTH, 170), fill=(239, 246, 255))
    draw.text((MARGIN, 48), "Image Denoising Web Application", font=TITLE_FONT, fill=(17, 24, 39))
    draw.text(
        (MARGIN, 108),
        "A simple FastAPI and TensorFlow project explained in easy words",
        font=SUBTITLE_FONT,
        fill=(55, 65, 81),
    )

    y = 220
    y = draw_section(
        draw,
        "Project Overview",
        "This project is a local web application that removes artificial noise from uploaded images. "
        "The user uploads a PNG or JPG image, the app converts it to grayscale, adds noise, sends it "
        "through an autoencoder model, and shows three results: original, noisy, and denoised.",
        y,
    )
    y = draw_section(
        draw,
        "Main Goal",
        "The goal is to demonstrate how a machine learning model can be connected to a real web app. "
        "It shows the complete flow from image upload to model prediction and final output display.",
        y,
    )
    y = draw_bullets(
        draw,
        "Technologies Used",
        [
            "FastAPI is used to create the backend server and API routes.",
            "HTML, CSS, and small JavaScript are used to build the user interface.",
            "TensorFlow and Keras are used to build and train the autoencoder model.",
            "Pillow and NumPy are used for image processing, resizing, grayscale conversion, and noise handling.",
            "Uvicorn is used to run the FastAPI app locally in the browser.",
        ],
        y,
    )
    y = draw_section(
        draw,
        "Project Workflow",
        "User uploads image -> Backend reads image -> Image is converted to grayscale -> Noise is added -> "
        "Noisy image is passed through the autoencoder -> Output is cleaned and sharpened -> Browser displays "
        "original, noisy, and denoised images.",
        y,
    )
    draw_footer(draw, 1)
    pages.append(page1)

    page2, draw = create_page()
    draw.rectangle((0, 0, PAGE_WIDTH, 130), fill=(240, 253, 244))
    draw.text((MARGIN, 45), "How The Project Works", font=TITLE_FONT, fill=(17, 24, 39))

    y = 180
    y = draw_section(
        draw,
        "Autoencoder Model",
        "An autoencoder is a neural network that learns to rebuild an image. For denoising, it receives "
        "a noisy image as input and learns to produce a cleaner image as output. This project uses a simple "
        "convolutional autoencoder trained on the MNIST handwritten digit dataset.",
        y,
        accent=(22, 163, 74),
    )
    y = draw_section(
        draw,
        "Model Training",
        "When the app starts, it checks for autoencoder.h5. If the file exists, the model is loaded. "
        "If it does not exist, the app downloads MNIST, adds noise to the training images, trains the "
        "autoencoder, and saves the model as autoencoder.h5 for future use.",
        y,
        accent=(22, 163, 74),
    )
    y = draw_bullets(
        draw,
        "Important Features",
        [
            "Upload an image from the browser.",
            "Display the original uploaded image clearly.",
            "Add artificial Gaussian noise to show the denoising process.",
            "Run the noisy image through the trained autoencoder model.",
            "Display and download the final denoised image.",
        ],
        y,
    )
    y = draw_section(
        draw,
        "Limitations",
        "The model is trained on MNIST, so it works best with simple grayscale or digit-like images. "
        "For complex real-world photos, a larger dataset and a stronger model such as U-Net would give "
        "better denoising quality.",
        y,
        accent=(245, 158, 11),
    )
    y = draw_section(
        draw,
        "How To Run",
        'Open PowerShell in the project folder and run:\n'
        'cd "D:\\Projects 1111\\AAI"\n'
        '.\\.venv\\Scripts\\python.exe -m uvicorn main:app --reload\n'
        "Then open http://127.0.0.1:8000 in the browser.",
        y,
        accent=(245, 158, 11),
    )
    draw_footer(draw, 2)
    pages.append(page2)

    pages[0].save(OUTPUT_PATH, save_all=True, append_images=pages[1:], resolution=150)
    print(f"Created: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_pdf()
