from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import Resize

from models import build_model, frequency_map, predict_image, resize_like_training

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = {
    "resnet": "resnet18",
    "dct": "resnet18_dct",
    "dct_rgb": "resnet18_dct_rgb",
    "fft": "resnet18_fft",
    "fft_rgb": "resnet18_fft_rgb",
}


@pytest.fixture
def image():
    return Image.open(ROOT / "samples" / "ai_knight.png").convert("RGB")


def test_images_are_shrunk_the_same_way_as_in_training(image):
    # The training code uses torchvision's Resize on PIL images.
    training = Resize((224, 224))(image)
    assert np.array_equal(np.asarray(resize_like_training(image)), np.asarray(training))


@pytest.mark.parametrize("mode, channels", [("dct", 1), ("dct_rgb", 3), ("fft", 2), ("fft_rgb", 6)])
def test_frequency_map_shapes(image, mode, channels):
    assert frequency_map(image, mode).shape == (channels, 64, 64)


@pytest.mark.parametrize("mode", FOLDERS)
def test_every_saved_model_recognizes_the_example(image, mode):
    path = ROOT / "artifacts" / FOLDERS[mode] / "best_model.pth"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(mode)
    model.load_state_dict(checkpoint["model_state_dict"])

    assert predict_image(image, model.eval(), torch.device("cpu"), mode) > 0.5
