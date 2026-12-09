import numpy as np
import pytest

from src import robustness


def test_translate_moves_pixels_with_black_fill():
    x = np.zeros((1, 28, 28), dtype=np.uint8)
    x[0, 10, 10] = 200
    right = robustness.translate(x, 0, 2)
    assert right[0, 10, 12] == 200 and right[0, 10, 10] == 0
    up = robustness.translate(np.full((1, 28, 28), 255, np.uint8), -1, 0)
    assert (up[0, -1] == 0).all() and (up[0, :-1] == 255).all()


def test_noise_is_seeded_clipped_and_shared():
    x = np.random.default_rng(1).integers(0, 256, (3, 28, 28), dtype=np.uint8)
    a, b = robustness.add_gaussian_noise(x, 0.1), robustness.add_gaussian_noise(x, 0.1)
    assert np.array_equal(a, b) and a.min() >= 0 and a.max() <= 255
    gray = np.full((50, 28, 28), 128, np.uint8)  # far from the clip limits
    assert (robustness.add_gaussian_noise(gray, 0.1) / 255 - 128 / 255).std() == pytest.approx(0.1, abs=0.005)


def test_conditions_from_policy():
    conds = robustness.conditions({"gaussian_noise_std": [0.05, 0.10], "translation_pixels": [1, 2]})
    names = [c[0] for c in conds]
    assert names[:3] == ["clean", "noise_0.05", "noise_0.10"] and len(names) == 11
    assert "shift_2px_left" in names


def test_test_split_requires_lock(tmp_path):
    with pytest.raises(PermissionError):
        robustness.robustness_registry(tmp_path / "r.json", tmp_path / "out", split="test")
