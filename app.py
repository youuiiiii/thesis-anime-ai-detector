"""Streamlit demo: streamlit run app.py"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from models import build_model, predict_image, resize_like_training

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "samples" / "ai_knight.png"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# name in the menu: (mode, folder in artifacts)
MODELS = {
    "RGB + DCT per color (best)": ("dct_rgb", "resnet18_dct_rgb"),
    "RGB + FFT per color": ("fft_rgb", "resnet18_fft_rgb"),
    "RGB only": ("resnet", "resnet18"),
    "RGB + DCT, grayscale": ("dct", "resnet18_dct"),
    "RGB + FFT, grayscale": ("fft", "resnet18_fft"),
}


@st.cache_resource(show_spinner="Loading the model...")
def load_model(mode: str, folder: str) -> torch.nn.Module:
    path = HERE / "artifacts" / folder / "best_model.pth"
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model = build_model(mode)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(DEVICE).eval()


@st.cache_data
def load_metrics(folder: str) -> dict:
    return json.loads((HERE / "artifacts" / folder / "test_metrics.json").read_text())


def spectrum(image: Image.Image) -> np.ndarray:
    """Log FFT magnitude scaled to 0-1. Low frequencies are in the center."""
    gray = np.asarray(resize_like_training(image).convert("L"), dtype=np.float32) / 255
    magnitude = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    return (magnitude - magnitude.min()) / (np.ptp(magnitude) + 1e-8)


def open_image(source) -> Image.Image | None:
    try:
        return ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file could not be opened as an image.")
        return None


st.set_page_config(page_title="AI or human anime art?", page_icon="🖌️")
st.title("Was this anime art made by AI?")
st.write(
    "Upload an illustration and the model from my undergraduate thesis gives its guess. "
    "It learned from 135,262 images."
)

upload = st.file_uploader("Illustration", type=["jpg", "jpeg", "png", "webp"])
use_sample = upload is None and st.toggle("Use the example image")
choice = st.selectbox("Model", MODELS)
mode, folder = MODELS[choice]

source = upload or (SAMPLE if use_sample else None)
image = open_image(source) if source else None

if image is not None:
    probability = predict_image(image, load_model(mode, folder), DEVICE, mode)
    is_ai = probability >= 0.5
    left, right = st.columns(2)

    with left:
        st.image(image, width="stretch")
    with right:
        st.metric("The model's guess", "Made by AI" if is_ai else "Made by a person")
        st.progress(probability, text=f"AI {probability:.1%}, person {1 - probability:.1%}")
        st.image(spectrum(image), caption="Frequency spectrum of the image", width="stretch")

    st.warning(
        "Do not use this to accuse anyone. The model is wrong for about 1 in 40 images in its "
        "own test set, and more often for styles and AI tools it has never seen."
    )

with st.expander("How good is this model?"):
    metrics = load_metrics(folder)
    accuracy, f1 = st.columns(2)
    accuracy.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    f1.metric("Macro F1", f"{metrics['f1_macro']:.4f}")
    st.caption(f"Measured on {metrics['num_test_samples']:,} test images the model never saw.")
