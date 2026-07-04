# Image Denoising Web Application

This project is a simple image denoising web app built with FastAPI, TensorFlow/Keras, and plain HTML/CSS/JavaScript.

## Features

- Upload a PNG or JPG image
- Convert the image to grayscale and resize it to 64x64 for the model
- Add artificial Gaussian noise
- Denoise the image using an autoencoder trained on MNIST
- View original, noisy, and denoised images in the browser
- Download the denoised result

## Project Structure

```text
project/
│── main.py
│── model.py
│── static/
│   ├── style.css
│── templates/
│   ├── index.html
│── autoencoder.h5
│── requirements.txt
```

## Installation

1. Create a virtual environment (recommended):

```bash
python -m venv venv
```

2. Activate the virtual environment:

```bash
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the App

```bash
uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000` in your browser.

## Notes

- On the first run, the app will train the autoencoder if `autoencoder.h5` does not exist yet.
- If an older model was trained with a different image size, the app retrains and replaces it automatically.
- After training finishes, the model is saved and reused in future runs.
