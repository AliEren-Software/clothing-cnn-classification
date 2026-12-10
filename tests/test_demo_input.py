import numpy as np
import pytest
from PIL import Image

from src.demo_input import prepare_upload, ranked_scores, to_fashion_mnist


def test_dark_garment_on_white_is_inverted_and_resized():
    pixels = np.full((60, 40), 255, np.uint8)
    pixels[15:45, 10:30] = 30
    x, inverted = to_fashion_mnist(Image.fromarray(pixels))
    assert inverted and x.shape == (28, 28) and x.dtype == np.uint8
    assert x[14, 14] > 150 and x[0, 0] < 10


def test_light_garment_on_black_is_kept():
    pixels = np.zeros((28, 28), np.uint8)
    pixels[6:22, 6:22] = 200
    x, inverted = to_fashion_mnist(Image.fromarray(pixels).convert("RGB"))
    assert not inverted and x[14, 14] > 150


def test_grayscale_step_and_gray_background_becomes_black():
    pixels = np.full((80, 80, 3), (150, 140, 130), np.uint8)  # coloured, mid-gray background
    pixels[20:60, 30:50] = (20, 30, 160)                       # dark blue garment
    steps = prepare_upload(Image.fromarray(pixels))
    assert steps["grayscale"].ndim == 2 and steps["inverted"]
    x = steps["model_input"]
    assert x[0, 0] == 0 and x[27, 27] == 0 and x[14, 14] > 200


def test_small_garment_is_cropped_to_fill_the_frame():
    pixels = np.zeros((200, 200), np.uint8)
    pixels[90:110, 95:105] = 220  # tiny light garment on black
    x, inverted = to_fashion_mnist(Image.fromarray(pixels))
    assert not inverted
    assert (x[:, 14] > 100).sum() >= 20  # spans most of the 28-pixel height


def test_large_photo_is_shrunk_first():
    steps = prepare_upload(Image.new("RGB", (3000, 1500), (255, 255, 255)))
    assert max(steps["grayscale"].shape) <= 512 and steps["model_input"].shape == (28, 28)


def test_ranked_scores():
    s = np.full(10, 0.05)
    s[6] = 0.55
    assert ranked_scores(s)[0] == ("Shirt", pytest.approx(0.55))
    with pytest.raises(ValueError):
        ranked_scores([1, 2])
