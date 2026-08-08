import numpy as np
from PIL import Image


# --- Color Math ---
def load_image(path, size=(200, 200), resampling=Image.Resampling.NEAREST):
    # def load_image(path, size=(200, 200), resampling=Image.Resampling.BILINEAR):
    img = Image.open(path).convert("RGB")
    img.thumbnail(size, resampling)
    return np.array(img)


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


# --- UI Helpers ---
def ansi_swatch(rgb_tuple):
    r, g, b = rgb_tuple
    return f"\033[38;2;{r};{g};{b}m██████\033[0m"


# --- Core Algorithm ---
def extract_colors(image_path, size=(200, 200)):
    print(f"\n[1/5] Loading and converting image...")
    img_rgb = load_image(image_path, size=size)
    pixels = img_rgb.reshape(-1, 3)
    total_pixels = len(pixels)

    linear_rgb = srgb_to_linear(pixels)
    oklab_pixels = linear_srgb_to_oklab(linear_rgb)

    # Global Context
    L_mean = np.mean(oklab_pixels[:, 0])

    # Rule 5: Neutral Cylinder
    C_all = np.sqrt(oklab_pixels[:, 1] ** 2 + oklab_pixels[:, 2] ** 2)
    neutral_mask = C_all < 0.025
    oklab_pixels[neutral_mask, 1] = 0.0
    oklab_pixels[neutral_mask, 2] = 0.0

    print(f"[2/5] Building Topology (Scott's Grid 12x24x24)...")
    grid_scale = np.array([12.0, 30.0, 30.0])
    binned = np.round(oklab_pixels * grid_scale)

    unique_bins, inverse_indices, counts = np.unique(
        binned, axis=0, return_inverse=True, return_counts=True
    )

    # Find the exact mathematical mean (Mode) of each bin
    raw_modes = np.zeros((len(unique_bins), 3))
    for i in range(len(unique_bins)):
        raw_modes[i] = np.mean(oklab_pixels[inverse_indices == i], axis=0)

    print(f"[3/5] Scoring Peaks (Psychological Volume + Contrast)...")
    # Score = sqrt(N) * (1 + w1*Chroma + w2*Luminance_Contrast)
    scores = np.zeros(len(raw_modes))
    mode_chromas = np.sqrt(raw_modes[:, 1] ** 2 + raw_modes[:, 2] ** 2)
    C_max = np.max(mode_chromas) if np.max(mode_chromas) > 0 else 1.0

    for i in range(len(raw_modes)):
        N = counts[i]
        L, a, b = raw_modes[i]
        C = mode_chromas[i]

        # Saliency Multipliers
        chroma_bonus = 5.0 * (C / C_max)
        contrast_bonus = 2.0 * abs(L - L_mean)

        scores[i] = np.sqrt(N) * (1.0 + chroma_bonus + contrast_bonus)

    # Sort strictly by Score (Heroes first)
    sort_idx = np.argsort(-scores)
    sorted_modes = raw_modes[sort_idx]
    sorted_counts = counts[sort_idx]
    sorted_scores = scores[sort_idx]

    print(f"[4/5] Semantic Deduplication (Mode-Snapping)...")
    accepted_modes = []
    accepted_counts = []
    accepted_scores = []

    NEUTRAL_CHROMA_LIMIT = 0.03
    DELTA_E_BASE = 0.05
    DELTA_L_NEUTRAL = 0.25
    DELTA_H_VIVID = 25.0

    HIGHLIGHT_DELTA_L = 0.15
    HIGHLIGHT_DELTA_C = 0.05

    for i in range(len(sorted_modes)):
        candidate = sorted_modes[i]
        count = sorted_counts[i]
        score = sorted_scores[i]

        if len(accepted_modes) == 0:
            accepted_modes.append(candidate)
            accepted_counts.append(count)
            accepted_scores.append(score)
            continue

        L_c, a_c, b_c = candidate
        C_c = np.sqrt(a_c**2 + b_c**2)
        h_c = np.degrees(np.arctan2(b_c, a_c)) % 360

        merged = False
        for idx, am in enumerate(accepted_modes):
            L_a, a_a, b_a = am
            C_a = np.sqrt(a_a**2 + b_a**2)
            h_a = np.degrees(np.arctan2(b_a, a_a)) % 360

            delta_E = np.linalg.norm(candidate - am)
            delta_L = abs(L_c - L_a)

            # 1. Geometric Overlap
            if delta_E < DELTA_E_BASE:
                merged = True
            # 2. Semantic Neutral Merge
            elif (
                C_c < NEUTRAL_CHROMA_LIMIT
                and C_a < NEUTRAL_CHROMA_LIMIT
                and delta_L < DELTA_L_NEUTRAL
            ):
                merged = True
            # 3. Semantic Hue Merge (Highlight-Aware Rule)
            elif C_c >= NEUTRAL_CHROMA_LIMIT and C_a >= NEUTRAL_CHROMA_LIMIT:
                delta_h = min(abs(h_c - h_a), 360 - abs(h_c - h_a))
                if delta_h < DELTA_H_VIVID:
                    # Highlight Rule: Don't merge if candidate is significantly brighter or more vibrant than the base
                    is_highlight = (L_c > L_a + HIGHLIGHT_DELTA_L) or (
                        C_c > C_a + HIGHLIGHT_DELTA_C
                    )
                    if not is_highlight:
                        merged = True

            if merged:
                # MODE SNAPPING: We DO NOT average the coordinates.
                # The Hero keeps its exact location. We just absorb the pixel mass and score.
                accepted_counts[idx] += count
                accepted_scores[idx] += score
                break

        if not merged:
            accepted_modes.append(candidate)
            accepted_counts.append(count)
            accepted_scores.append(score)

    accepted_modes = np.array(accepted_modes)
    accepted_counts = np.array(accepted_counts)
    accepted_scores = np.array(accepted_scores)

    # Accent Shield: Drop tiny background noise
    # Dynamic Perceptual Saliency Filter (The True Accent Shield)
    # A color survives if it is structurally significant OR it is a vivid accent.
    # What counts as "vivid" scales with the most vibrant color in the image.
    C_max_accepted = (
        np.max(np.sqrt(accepted_modes[:, 1] ** 2 + accepted_modes[:, 2] ** 2))
        if len(accepted_modes) > 0
        else 1.0
    )
    MIN_STRUCTURAL_COVERAGE = 0.005  # 0.5% of total pixels
    MIN_ACCENT_COVERAGE = 0.001  # 0.1% of total pixels (hard floor for noise)
    MIN_ACCENT_CHROMA = max(0.04, C_max_accepted * 0.33)

    final_modes = []
    final_scores = []
    final_counts = []

    for i in range(len(accepted_modes)):
        cov_ratio = accepted_counts[i] / total_pixels
        L, a, b = accepted_modes[i]
        C = np.sqrt(a**2 + b**2)

        is_structural = cov_ratio >= MIN_STRUCTURAL_COVERAGE
        is_accent = (C >= MIN_ACCENT_CHROMA) and (cov_ratio >= MIN_ACCENT_COVERAGE)

        if is_structural or is_accent:
            final_modes.append(accepted_modes[i])
            final_scores.append(accepted_scores[i])
            final_counts.append(accepted_counts[i])

    final_modes = np.array(final_modes)
    final_scores = np.array(final_scores)
    final_counts = np.array(final_counts)

    if len(final_modes) == 0:
        final_modes = accepted_modes[:1]
        final_scores = accepted_scores[:1]
        final_counts = accepted_counts[:1]

    print(f"[5/5] Reality Snap and Ranking...")
    palette = []

    for i in range(len(final_modes)):
        # Reality Snap: Find the exact closest real pixel in the image to the mathematical mode
        dists = np.linalg.norm(oklab_pixels - final_modes[i], axis=1)
        idx = np.argmin(dists)
        real_oklab_pixel = oklab_pixels[idx : idx + 1]

        real_linear = oklab_to_linear_srgb(real_oklab_pixel)
        real_srgb = linear_to_srgb(real_linear)[0]

        pixel_chroma = np.sqrt(
            real_oklab_pixel[0][1] ** 2 + real_oklab_pixel[0][2] ** 2
        )

        palette.append(
            {
                "rgb": real_srgb,
                "hex": "#{:02x}{:02x}{:02x}".format(
                    real_srgb[0], real_srgb[1], real_srgb[2]
                ),
                "coverage": (final_counts[i] / total_pixels) * 100,
                "chroma": pixel_chroma,
                "score": final_scores[i],
            }
        )

    # Rank by Saliency Score, not just blind coverage
    palette.sort(key=lambda x: x["score"], reverse=True)
    return palette


# --- Terminal Output ---
def print_ansi_palette(palette):
    print("\n" + "=" * 80)
    print(" 🎨 FINAL HUMAN-CENTRIC PALETTE (Ranked by Salience)")
    print("=" * 80)
    for idx, color in enumerate(palette):
        r, g, b = color["rgb"]
        swatch = ansi_swatch(color["rgb"])
        type_label = "Neutral" if color["chroma"] < 0.025 else "Vivid"

        print(
            f" {idx + 1:>2}. {swatch} {color['hex']} | "
            f"Score: {color['score']:>6.1f} | "
            f"Coverage: {color['coverage']:>5.2f}% | "
            f"Chroma: {color['chroma']:.3f} ({type_label})"
        )
    print("=" * 80 + "\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        print("Please provide an image path: python human_extractor_final.py image.jpg")
        sys.exit(1)

    results = extract_colors(img_path)
    print_ansi_palette(results)
