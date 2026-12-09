import numpy as np
import pytest
from PIL import Image

from src.demo_input import ranked_scores, to_fashion_mnist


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


def test_ranked_scores():
    s = np.full(10, 0.05)
    s[6] = 0.55
    assert ranked_scores(s)[0] == ("Shirt", pytest.approx(0.55))
    with pytest.raises(ValueError):
        ranked_scores([1, 2])
