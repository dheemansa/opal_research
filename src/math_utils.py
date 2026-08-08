import numpy as np

def srgb_to_linear(rgb_8bit):
    rgb = rgb_8bit / 255.0
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

def linear_to_srgb(rgb_linear):
    rgb_linear = np.clip(rgb_linear, 0, 1)
    rgb = np.where(
        rgb_linear <= 0.0031308,
        rgb_linear * 12.92,
        1.055 * (rgb_linear ** (1 / 2.4)) - 0.055,
    )
    return (rgb * 255).astype(np.uint8)

def linear_srgb_to_oklab(rgb):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    oklab = np.zeros_like(rgb)
    oklab[:, 0] = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    oklab[:, 1] = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    oklab[:, 2] = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return oklab

def oklab_to_linear_srgb(oklab):
    L, a, b = oklab[:, 0], oklab[:, 1], oklab[:, 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_**3, m_**3, s_**3
    rgb = np.zeros_like(oklab)
    rgb[:, 0] = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    rgb[:, 1] = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    rgb[:, 2] = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return rgb

def compute_local_cohesion_map(oklab_image_2d, threshold=0.04):
    """
    oklab_image_2d: shape (H, W, 3)
    Returns a 1D array of cohesion scores (0.0 to 1.0) for each pixel.
    """
    H, W, _ = oklab_image_2d.shape
    
    thresh_sq = threshold ** 2
    
    # Calculate squared Euclidean distances to neighbors
    dist_sq_right = np.sum((oklab_image_2d[:, :-1, :] - oklab_image_2d[:, 1:, :]) ** 2, axis=-1)
    dist_sq_down  = np.sum((oklab_image_2d[:-1, :, :] - oklab_image_2d[1:, :, :]) ** 2, axis=-1)
    
    match_right = (dist_sq_right < thresh_sq).astype(float)
    match_down  = (dist_sq_down < thresh_sq).astype(float)
    
    pixel_matches = np.zeros((H, W))
    
    pixel_matches[:, :-1] += match_right
    pixel_matches[:, 1:]  += match_right
    pixel_matches[:-1, :] += match_down
    pixel_matches[1:, :]  += match_down
    
    cohesion_map = pixel_matches / 4.0
    return cohesion_map.flatten()
