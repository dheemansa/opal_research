import argparse
import numpy as np
import math

from image_utils import load_image, ansi_swatch
from math_utils import (
    srgb_to_linear,
    linear_srgb_to_oklab,
    oklab_to_linear_srgb,
    linear_to_srgb,
)
from quantizer_variance import optimal_variance_quantize
from grouping_smart_hue_v2 import group_palette_smart_hue_v2


def calculate_peak_score(color: dict) -> float:
    L, a, b = color["oklab"]
    c = math.sqrt(a**2 + b**2)
    return c * min(L, 0.7) * math.sqrt(color.get("coverage", 1.0))


def main():
    parser = argparse.ArgumentParser(
        description="Essense Smart Hue v2 with Family-Level Cohesion/Spread and Pre/Post Filters."
    )
    parser.add_argument("image_path", help="Path to the source image.")
    parser.add_argument(
        "--colors", type=int, default=256, help="Quantization count (K)."
    )
    parser.add_argument(
        "--debug", action="store_true", help="Show all groups and scores."
    )
    parser.add_argument(
        "--dither",
        action="store_true",
        help="Use bilinear filtering to smooth heavily dithered images.",
    )
    args = parser.parse_args()

    # 1. Extraction
    img_rgb = load_image(args.image_path, (200, 200), dither=args.dither)
    H_img, W_img = img_rgb.shape[:2]
    pixels = img_rgb.reshape(-1, 3)

    linear_rgb = srgb_to_linear(pixels)
    oklab_pixels = linear_srgb_to_oklab(linear_rgb)

    # --- Rule 5: Neutral Cylinder ---
    C_all = np.sqrt(oklab_pixels[:, 1] ** 2 + oklab_pixels[:, 2] ** 2)
    neutral_mask = C_all < 0.025
    oklab_pixels[neutral_mask, 1] = 0.0
    oklab_pixels[neutral_mask, 2] = 0.0

    original_indices = np.arange(len(oklab_pixels))
    oklab_pixels_4d = np.column_stack((oklab_pixels, original_indices))

    # Fast 4D Quantization
    palette_data = optimal_variance_quantize(oklab_pixels_4d, num_colors=args.colors)

    # --- Accent Shield & Nearest Neighbor Merge ---
    max_c = 0.0
    for pd in palette_data:
        _, a, b = pd["oklab"]
        c = math.sqrt(a**2 + b**2)
        if c > max_c:
            max_c = c
    if max_c == 0:
        max_c = 1.0

    MIN_STRUCTURAL_COVERAGE = 0.005  # 0.5%
    MIN_ACCENT_COVERAGE = 0.001  # 0.1%
    MIN_ACCENT_CHROMA = max(0.04, max_c * 0.33)

    survivors = []
    rejects = []

    for pd in palette_data:
        _, a, b = pd["oklab"]
        c = math.sqrt(a**2 + b**2)
        cov = pd["coverage"]

        is_structural = cov >= MIN_STRUCTURAL_COVERAGE
        is_accent = (c >= MIN_ACCENT_CHROMA) and (cov >= MIN_ACCENT_COVERAGE)

        if is_structural or is_accent:
            survivors.append(pd)
        else:
            rejects.append(pd)

    if not survivors:
        survivors = rejects[:1]
        rejects = rejects[1:]

    # Merge rejects into the nearest survivor in OKLab space
    for r in rejects:
        min_dist = float("inf")
        nearest_survivor = None
        for s in survivors:
            d = math.sqrt(sum((x - y) ** 2 for x, y in zip(r["oklab"], s["oklab"])))
            if d < min_dist:
                min_dist = d
                nearest_survivor = s

        if nearest_survivor is not None:
            nearest_survivor["pixel_indices"] = np.concatenate(
                (nearest_survivor["pixel_indices"], r["pixel_indices"])
            )
            nearest_survivor["coverage"] += r["coverage"]
            nearest_survivor["count"] += r["count"]

    palette_data = survivors

    # Recompute RGB for remaining palette
    for pd in palette_data:
        real_linear = oklab_to_linear_srgb(np.array([pd["oklab"]]))
        pd["rgb"] = linear_to_srgb(real_linear)[0]

    # 2. Optimized Grouping (Smart Hue v2)
    # Group boxes into families
    families = group_palette_smart_hue_v2(
        palette_data, initial_threshold=0.30, decay=0.05
    )

    if not families:
        print("No colors extracted.")
        return

    # 3. Posterize Image at the FAMILY Level
    # Assign each pixel the ID of its family.
    labels_1d = np.full(len(oklab_pixels), -1, dtype=int)
    for label, box_indices in families.items():
        for box_idx in box_indices:
            pd = palette_data[box_idx]
            if len(pd["pixel_indices"]) > 0:
                labels_1d[pd["pixel_indices"]] = label

    labels_2d = labels_1d.reshape((H_img, W_img))

    # Family-Level Cohesion Math
    match_right = (labels_2d[:, :-1] == labels_2d[:, 1:]).astype(float)
    match_down = (labels_2d[:-1, :] == labels_2d[1:, :]).astype(float)

    pixel_matches = np.zeros((H_img, W_img))
    pixel_matches[:, :-1] += match_right
    pixel_matches[:, 1:] += match_right
    pixel_matches[:-1, :] += match_down
    pixel_matches[1:, :] += match_down

    cohesion_1d = (pixel_matches / 4.0).flatten()

    Y_img, X_img = np.indices((H_img, W_img))
    X_norm = X_img.flatten() / float(W_img)
    Y_norm = Y_img.flatten() / float(H_img)

    # 4. Family Scoring and Metrics
    family_metrics = {}

    for label, box_indices in families.items():
        # Gather all pixel indices for this family
        fam_pixel_indices = []
        for box_idx in box_indices:
            fam_pixel_indices.append(palette_data[box_idx]["pixel_indices"])
        fam_pixel_indices = (
            np.concatenate(fam_pixel_indices)
            if fam_pixel_indices
            else np.array([], dtype=int)
        )

        fam_coverage = len(fam_pixel_indices) / len(oklab_pixels)

        if len(fam_pixel_indices) > 0:
            var_x = np.var(X_norm[fam_pixel_indices])
            var_y = np.var(Y_norm[fam_pixel_indices])
            fam_spread = math.sqrt(var_x + var_y)
            fam_cohesion = np.mean(cohesion_1d[fam_pixel_indices])
        else:
            fam_spread = 0.0
            fam_cohesion = 0.0

        # Find the Peak Box in the family
        best_box = max((palette_data[i] for i in box_indices), key=calculate_peak_score)

        Peak_L, a, b = best_box["oklab"]
        Peak_C = math.sqrt(a**2 + b**2)

        # Unified Object Scoring
        if Peak_L > 0.87 and Peak_C < 0.05:
            score = 0.0
        else:
            score = (
                ((Peak_C * min(Peak_L, 0.7)) ** 2)
                * math.sqrt(fam_coverage)
                * fam_cohesion
            ) / max(math.sqrt(fam_spread) + 0.1, 0.01)

        family_metrics[label] = {
            "score": score,
            "coverage": fam_coverage,
            "cohesion": fam_cohesion,
            "spread": fam_spread,
            "peak_box": best_box,
            "boxes": box_indices,
        }

    winner_label = max(family_metrics, key=lambda k: family_metrics[k]["score"])
    winner_metrics = family_metrics[winner_label]
    best_color = winner_metrics["peak_box"]

    # 5. Presentation
    if args.debug:
        print("=" * 80)
        print(" 🎨 ALL GROUPS (FAMILY-LEVEL SPATIAL METRICS)")
        print("=" * 80)

        sorted_labels = sorted(
            family_metrics.keys(),
            key=lambda k: family_metrics[k]["score"],
            reverse=True,
        )
        for label in sorted_labels:
            metrics = family_metrics[label]
            score = metrics["score"]
            fam_cov = metrics["coverage"] * 100
            fam_coh = metrics["cohesion"]
            fam_spr = metrics["spread"]
            peak_box = metrics["peak_box"]

            header = f"Family {label}" + (" [WINNER]" if label == winner_label else "")
            print(
                f"\n {header} - Score: {score:.6f} | Fam Cov: {fam_cov:.2f}% | Fam Coh: {fam_coh:.3f} | Fam Spr: {fam_spr:.3f}"
            )
            print("-" * 80)

            sorted_colors_lable = sorted(
                metrics["boxes"], key=lambda x: palette_data[x]["oklab"][0]
            )

            for idx in sorted_colors_lable:
                color = palette_data[idx]
                r, g, b = color["rgb"]
                swatch = ansi_swatch((r, g, b))
                hex_code = "#{:02x}{:02x}{:02x}".format(r, g, b)
                cov = color["coverage"] * 100
                L, a, b_oklab = color["oklab"]
                c = math.sqrt(a**2 + b_oklab**2)
                h = math.atan2(b_oklab, a)
                h_deg = math.degrees(h) if h >= 0 else math.degrees(h + 2 * math.pi)

                marker = "*" if color is peak_box else " "
                print(
                    f"  {marker} {swatch} {hex_code} | "
                    f"L: {L:.3f}, C: {c:.3f}, H: {h_deg:5.1f}° | Box Cov: {cov:>5.2f}%"
                )

    print("\n" + "=" * 80)
    print(" ✨ ESSENSE COLOR (SMART HUE V2 + FAMILY METRICS)")
    print("=" * 80)
    r, g, b = best_color["rgb"]
    swatch = ansi_swatch((r, g, b))
    hex_code = "#{:02x}{:02x}{:02x}".format(r, g, b)
    L, a, b_oklab = best_color["oklab"]
    c = math.sqrt(a**2 + b_oklab**2)
    h = math.atan2(b_oklab, a)
    h_deg = math.degrees(h) if h >= 0 else math.degrees(h + 2 * math.pi)

    fam_cov = winner_metrics["coverage"] * 100
    fam_coh = winner_metrics["cohesion"]
    fam_spr = winner_metrics["spread"]

    print(
        f" {swatch} {hex_code} | L: {L:.3f}, C: {c:.3f}, H: {h_deg:5.1f}° | "
        f"Fam Cov: {fam_cov:>5.2f}% | Fam Coh: {fam_coh:.3f} | Fam Spr: {fam_spr:.3f}"
    )
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
