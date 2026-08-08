import sys
import os

# Add the directory containing the compiled extension to path so it can be imported
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import fast_loader


def load_image(path, size=(200, 200), dither=False):
    """Loads an image, converts to RGB. Uses Bilinear if dither=True, else Nearest-Neighbor."""
    if dither:
        import numpy as np
        from PIL import Image
        img = Image.open(path).convert("RGB")
        img.thumbnail(size, Image.Resampling.BILINEAR)
        return np.array(img)
    else:
        max_dim = max(size)
        return fast_loader.load_image(path, max_dim)


def ansi_swatch(rgb_tuple):
    """Returns a terminal-printable swatch for the given RGB color."""
    r, g, b = rgb_tuple
    return f"\033[38;2;{r};{g};{b}m██████\033[0m"
