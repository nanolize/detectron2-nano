import random

import numpy as np

__all__ = ["colormap", "random_color", "random_colors"]

# fmt: off
# RGB triples in thousandths: Detectron's colormap without most of its grays
_COLORS = (
    np.array([
        0, 447, 741, 850, 325, 98, 929, 694, 125, 494, 184, 556, 466, 674, 188,
        301, 745, 933, 635, 78, 184, 300, 300, 300, 600, 600, 600, 1000, 0, 0,
        1000, 500, 0, 749, 749, 0, 0, 1000, 0, 0, 0, 1000, 667, 0, 1000,
        333, 333, 0, 333, 667, 0, 333, 1000, 0, 667, 333, 0, 667, 667, 0,
        667, 1000, 0, 1000, 333, 0, 1000, 667, 0, 1000, 1000, 0, 0, 333, 500,
        0, 667, 500, 0, 1000, 500, 333, 0, 500, 333, 333, 500, 333, 667, 500,
        333, 1000, 500, 667, 0, 500, 667, 333, 500, 667, 667, 500, 667, 1000, 500,
        1000, 0, 500, 1000, 333, 500, 1000, 667, 500, 1000, 1000, 500, 0, 333, 1000,
        0, 667, 1000, 0, 1000, 1000, 333, 0, 1000, 333, 333, 1000, 333, 667, 1000,
        333, 1000, 1000, 667, 0, 1000, 667, 333, 1000, 667, 667, 1000, 667, 1000, 1000,
        1000, 0, 1000, 1000, 333, 1000, 1000, 667, 1000, 333, 0, 0, 500, 0, 0,
        667, 0, 0, 833, 0, 0, 1000, 0, 0, 0, 167, 0, 0, 333, 0,
        0, 500, 0, 0, 667, 0, 0, 833, 0, 0, 1000, 0, 0, 0, 167,
        0, 0, 333, 0, 0, 500, 0, 0, 667, 0, 0, 833, 0, 0, 1000,
        0, 0, 0, 143, 143, 143, 857, 857, 857, 1000, 1000, 1000,
    ]) / 1000
).astype(np.float32).reshape(-1, 3)
# fmt: on


def _scaled(colors, rgb, maximum):
    colors = colors * maximum
    return colors if rgb else colors[..., ::-1]


def colormap(rgb=False, maximum=255):
    """Nx3 float32 colors in [0, maximum] (255 or 1), BGR unless rgb."""
    assert maximum in [255, 1], maximum
    return _scaled(_COLORS, rgb, maximum)


def random_color(rgb=False, maximum=255):
    return _scaled(_COLORS[np.random.randint(0, len(_COLORS))], rgb, maximum)


def random_colors(N, rgb=False, maximum=255):
    """A list of N distinct colors."""
    return [_scaled(_COLORS[i], rgb, maximum) for i in random.sample(range(len(_COLORS)), N)]


if __name__ == "__main__":
    import cv2

    size = 100
    H, W = 10, 10
    canvas = np.random.rand(H * size, W * size, 3).astype("float32")
    for idx, color in enumerate(_COLORS[: H * W]):
        h, w = divmod(idx, W)
        canvas[h * size : (h + 1) * size, w * size : (w + 1) * size] = color
    cv2.imshow("a", canvas)
    cv2.waitKey(0)
