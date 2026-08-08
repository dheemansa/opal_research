import argparse
import numpy as np
import math
import os
import sys

# Ensure we can import from v12
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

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
    return c * min(L, 0.8)

def get_best_family_color(palette_data, indices):
    best_box = max((palette_data[i] for i in indices), key=calculate_peak_score)
    real_linear = oklab_to_linear_srgb(np.array([best_box["oklab"]]))
    rgb = linear_to_srgb(real_linear)[0]
    return rgb

def find_all_images(directory: str) -> list[str]:
    valid_exts = {".png", ".jpg", ".jpeg", ".webp"}
    images = []
    for root, _, files in os.walk(directory):
        for file in files:
            if os.path.splitext(file)[1].lower() in valid_exts:
                images.append(os.path.join(root, file))
    return images

def process_image_comparative(image_path):
    # 1. Extraction
    try:
        img_rgb = load_image(image_path, (200, 200))
    except Exception as e:
        return None
        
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
    palette_data = optimal_variance_quantize(oklab_pixels_4d, num_colors=256)

    # --- Accent Shield & Nearest Neighbor Merge ---
    max_c = 0.0
    for pd in palette_data:
        _, a, b = pd["oklab"]
        c = math.sqrt(a**2 + b**2)
        if c > max_c: max_c = c
    if max_c == 0: max_c = 1.0

    MIN_STRUCTURAL_COVERAGE = 0.005
    MIN_ACCENT_COVERAGE = 0.001
    MIN_ACCENT_CHROMA = max(0.04, max_c * 0.33)

    survivors, rejects = [], []
    for pd in palette_data:
        _, a, b = pd["oklab"]
        c = math.sqrt(a**2 + b**2); cov = pd["coverage"]
        if cov >= MIN_STRUCTURAL_COVERAGE or (c >= MIN_ACCENT_CHROMA and cov >= MIN_ACCENT_COVERAGE):
            survivors.append(pd)
        else:
            rejects.append(pd)

    if not survivors and rejects:
        survivors = rejects[:1]; rejects = rejects[1:]

    for r in rejects:
        min_dist = float('inf'); nearest_survivor = None
        for s in survivors:
            d = math.sqrt(sum((x - y) ** 2 for x, y in zip(r["oklab"], s["oklab"])))
            if d < min_dist: min_dist = d; nearest_survivor = s
        if nearest_survivor:
            nearest_survivor["pixel_indices"] = np.concatenate((nearest_survivor["pixel_indices"], r["pixel_indices"]))
            nearest_survivor["coverage"] += r["coverage"]
            nearest_survivor["count"] += r["count"]
    palette_data = survivors

    # 2. Optimized Grouping
    families = group_palette_smart_hue_v2(palette_data, initial_threshold=0.30, decay=0.05)
    if not families: return None

    # 3. Posterize & Spatial Math
    labels_1d = np.full(len(oklab_pixels), -1, dtype=int)
    for label, box_indices in families.items():
        for box_idx in box_indices:
            if len(palette_data[box_idx]["pixel_indices"]) > 0:
                labels_1d[palette_data[box_idx]["pixel_indices"]] = label
    
    labels_2d = labels_1d.reshape((H_img, W_img))
    match_right = (labels_2d[:, :-1] == labels_2d[:, 1:]).astype(float)
    match_down = (labels_2d[:-1, :] == labels_2d[1:, :]).astype(float)
    pixel_matches = np.zeros((H_img, W_img))
    pixel_matches[:, :-1] += match_right; pixel_matches[:, 1:] += match_right
    pixel_matches[:-1, :] += match_down; pixel_matches[1:, :] += match_down
    cohesion_1d = (pixel_matches / 4.0).flatten()

    Y_img, X_img = np.indices((H_img, W_img))
    X_norm = X_img.flatten() / float(W_img)
    Y_norm = Y_img.flatten() / float(H_img)

    # 4. Comparative Scoring
    scores_unified = {}
    scores_summed = {}
    
    for label, box_indices in families.items():
        fam_pixel_indices = []
        total_fam_power = 0.0
        for box_idx in box_indices:
            pd = palette_data[box_idx]
            fam_pixel_indices.append(pd["pixel_indices"])
            L, a, b = pd["oklab"]; C = math.sqrt(a**2 + b**2); cov = pd["coverage"]
            if not (L > 0.87 and C < 0.05):
                total_fam_power += ((C * min(L, 0.8)) ** 2) * math.sqrt(cov)

        fam_pixel_indices = np.concatenate(fam_pixel_indices) if fam_pixel_indices else np.array([], dtype=int)
        fam_coverage = len(fam_pixel_indices) / len(oklab_pixels)
        
        if len(fam_pixel_indices) > 0:
            fam_spread = math.sqrt(np.var(X_norm[fam_pixel_indices]) + np.var(Y_norm[fam_pixel_indices]))
            fam_cohesion = np.mean(cohesion_1d[fam_pixel_indices])
        else:
            fam_spread, fam_cohesion = 0.0, 0.0
            
        # Formula 1: Unified Object
        best_box = max((palette_data[i] for i in box_indices), key=calculate_peak_score)
        Peak_L, a, b = best_box["oklab"]; Peak_C = math.sqrt(a**2 + b**2)
        if Peak_L > 0.87 and Peak_C < 0.05:
            scores_unified[label] = 0.0
        else:
            scores_unified[label] = (((Peak_C * min(Peak_L, 0.8)) ** 2) * math.sqrt(fam_coverage) * fam_cohesion) / max(math.sqrt(fam_spread), 0.01)

        # Formula 2: Summed Box Power
        scores_summed[label] = (total_fam_power * fam_cohesion) / max(math.sqrt(fam_spread), 0.01)

    winner_unified = max(scores_unified, key=scores_unified.get)
    winner_summed = max(scores_summed, key=scores_summed.get)
    
    rgb_u = get_best_family_color(palette_data, families[winner_unified])
    rgb_s = get_best_family_color(palette_data, families[winner_summed])
    
    return (winner_unified, rgb_u), (winner_summed, rgb_s)

def main():
    wallpaper_dir = os.path.expanduser("~/Pictures/Wallpapers")
    images = find_all_images(wallpaper_dir)
    print(f"Analyzing {len(images)} wallpapers...\n")
    
    diff_count = 0
    total_valid = 0
    
    for img_path in images:
        result = process_image_comparative(img_path)
        if not result: continue
        
        total_valid += 1
        (w1, rgb1), (w2, rgb2) = result
        if w1 != w2:
            diff_count += 1
            sw1 = ansi_swatch(rgb1)
            sw2 = ansi_swatch(rgb2)
            print(f"DIFF: {os.path.basename(img_path)}")
            print(f"  -> Unified Winner: Family {w1} {sw1} #{rgb1[0]:02x}{rgb1[1]:02x}{rgb1[2]:02x}")
            print(f"  -> Summed Winner:  Family {w2} {sw2} #{rgb2[0]:02x}{rgb2[1]:02x}{rgb2[2]:02x}\n")

    print("=" * 40)
    print(f"Total Processed: {total_valid}")
    print(f"Images with Different Winners: {diff_count} ({(diff_count/total_valid)*100:.1f}%)")
    print("=" * 40)

if __name__ == "__main__":
    main()
