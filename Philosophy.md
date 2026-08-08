# The Philosophy of Human-Centric Color Extraction

## Abstract

Traditional color extraction algorithms (like standard K-Means in RGB/Lab) are built for spectrophotometers, not human
eyes. They treat every pixel as an equally important data point and rely on rigid, spherical distance metrics. This
leads to failures: slicing smooth gradients into muddy intermediate bands, and demanding a human guess the "correct"
number of colors ($K$) in advance.

Furthermore, traditional tools only return a "dumb" hex code. This document defines the core rules for an extraction
engine built from first principles. It relies on **Density Peak Mode-Seeking** to find natural color families, and
outputs rich, perceptually accurate metadata (Coverage and Cohesion) to describe how the human eye actually experiences
those colors in the image.

---

## Part 1: The Physics of Extraction (Finding the Colors)

### 1. The Principle of Honest Pixels (Downsampling)

If faster processing is required, the image must be resized using **Nearest-Neighbor** interpolation.

- **The Psychology:** Human vision identifies objects by sharp boundaries and distinct colors.
- **The Math:** Bilinear or bicubic downsampling mathematically invents transition colors (muddy browns, dull greys)
  that do not exist in the source image. Nearest-neighbor acts as an honest sieve, preserving the absolute purity of the
  original pixels.
- **The Dither Caveat:** Nearest-neighbor has a critical limitation when dealing with images that have been aggressively
  dithered (e.g., via Lutgen) to match a specific low-color palette. Dithering uses microscopic checkerboard patterns of
  distinct colors to trick the human eye into perceiving a blended, intermediate color. Nearest-neighbor extraction will
  capture the raw, unblended checkerboard colors, which are technically mathematically present but functionally
  invisible to the human eye. In these specific edge cases, **bilinear or bicubic interpolation** becomes necessary to
  artificially "squint" and blend the dithered pixels back into the smooth colors the eye actually perceives.

### 2. The Uniformity Mandate (OKLab Space)

All distance and density calculations must occur in the **OKLab** color space.

- **The Psychology:** A human perceives a 10% shift in yellow exactly the same as a 10% shift in blue.
- **The Math:** sRGB is built for monitor hardware, not human retinas. OKLab is perceptually uniform, ensuring that our
  mathematical thresholds align 1:1 with "Just Noticeable Differences" (JND) in human vision.

### 3. The "No Guessing" Rule (Abandoning $K$)

The user should never have to supervise the algorithm by guessing $K$ (the number of colors).

- **The Psychology:** Humans don't look at an image and say, "Find exactly 6 colors." They say, "Find the colors that
  matter."
- **The Math:** Underestimating $K$ forces an algorithm to merge dissimilar data, producing mud. By shifting to
  **Density Peak Mode-Seeking** (finding the highest density peaks in a 3D histogram), the image naturally dictates its
  own palette size based on its actual structural topology.

### 4. Relative Chroma Salience (The Accent Shield)

A low-coverage, highly colorful pixel is only important if the rest of the image is dull.

- **The Psychology (Simultaneous Contrast):** If an image is mostly neon cyberpunk pinks and blues, a tiny splash of
  vivid green is expected background noise; the brain filters it out. But if the image is a moody, muted grey fog, a
  single yellow raincoat screams for attention.
- **The Math:** The survival threshold for low-coverage colors must scale dynamically. We calculate the average chroma
  of the highest-coverage colors. If the image is natively vivid, the "Accent Shield" goes up, blocking minor peaks. If
  the image is muted, the shield drops, allowing tiny, high-chroma accents into the final palette.

### 5. The Neutral Cylinder (Hue Blindness)

Hue does not matter for very low-chroma colors. A 0.01-chroma "pink-grey" is perceptually identical to a 0.01-chroma
"blue-grey".

- **The Psychology:** The human eye relies strictly on the lightness/structural axis to process shadows and highlights.
- **The Math:** In 3D color space, calculating the hue angle near the center axis involves dividing by tiny, noisy
  numbers. We define a "Neutral Cylinder" ($C < \sim 0.02$). Any pixel falling inside this cylinder is instantly
  stripped of its hue and forced onto a pure 1D grayscale line.

### 6. Mode-Snapping over Averaging (Gradient Resolution)

When extracting a color from a cluster, the algorithm must snap to the most dense extreme, not the mathematical average.

- **The Psychology:** Averaging a gradient produces the muddy transition color in the middle. Humans name the extremes
  ("Red" and "Yellow").
- **The Math:** By abandoning K-Means centroids (which average the data), we simply query the cluster for its absolute
  highest-density point. Pure colors group densely, while gradient bridges and anti-aliased edge pixels are sparse. The
  Mode naturally snaps to the pure, vivid origin of the color.

### 7. The Reality Snap (Gamut Safety)

A continuous mathematical color space must ultimately answer to a discrete digital reality.

- **The Psychology:** The algorithm must return an authentic color that physically exists in the user's image, not a
  theoretical hallucination.
- **The Math:** Because OKLab is non-orthogonal, mathematical peaks can fall outside the renderable sRGB gamut, leading
  to clipped or artificial colors upon conversion. Once the density peak (Mode) is found in OKLab, the algorithm
  performs a final $L_2$ distance check to "snap" to the nearest _actual pixel_ from the source image.

---

## Part 2: The Psychology of Output (Describing the Colors)

A color extraction tool should not just output a list of hex codes. It must describe how the color structurally exists
within the image. Every extracted color will report three distinct metrics:

### A. The Reality Color (The "True" Color)

The exact sRGB value retrieved after the Reality Snap. This represents the purest, most concentrated, and physically
present version of the color family, completely free of muddy averaging and gamut clipping.

### B. Perceptual Coverage

Instead of counting only the exact matching pixels, this metric represents the total volume of the color's "Basin of
Attraction."

- If the Mode is "Pure Red," the Perceptual Coverage includes the pure red pixels, the slightly darker red pixels in the
  shadows, and the anti-aliased red pixels on the edges. It accurately tells the user, "This entire color family takes
  up X% of the canvas."

### C. Spatial Cohesion(Future Plan after perfecting the extraction)

A metric (0.0 to 1.0) defining the texture and grouping of the color, calculated by evaluating the local neighborhoods
of the pixels belonging to this cluster.

- **High Cohesion (Solid):** The color exists in solid blocks or shapes. (Note: Two distinct, solid shapes on opposite
  sides of the image still yield High Cohesion, because local contiguity is high, avoiding the trap of global X/Y
  variance).
- **Low Cohesion (Scattered):** The color exists as fine noise, thin wireframes, or scattered film grain.
- **Utility:** This allows a developer or designer to know immediately if a color is a "Background/Object" (High
  Cohesion) or a "Texture/Highlight" (Low Cohesion).

---

## The Proposed Architecture Pipeline

1. **Prep:** Nearest-Neighbor Downsample (or Bilinear for heavily dithered images) $\to$ Convert to OKLab.
2. **Spatial Context Extraction:** Calculate the "Spatial Cohesion" of every pixel to mathematically determine if it
   belongs to a solid block of color or is scattered noise.
3. **Optimal Variance Quantization (Extraction):** Instead of standard clustering, we place all pixels into a single box
   and recursively split the box along the axis of highest OKLab variance, aiming for a maximum of 256 highly
   representative colors.
    - _The JND Floor:_ Any variance below $(1 \text{ JND})^2$ (Just Noticeable Difference) is treated mathematically as
      $0$. If all remaining color boxes have $0$ effective variance, the subdivision halts early. This naturally
      discovers the true number of colors in an image without forcing artificial, imperceptible cuts.
4. **The Reality Snap:** The center (medoid) of each resulting variance box is snapped to the nearest actual source
   pixel to guarantee gamut safety and authenticity.
5. **Metadata Aggregation:** Calculate Perceptual Coverage (fraction of pixels inside the variance box) and aggregate
   the average Spatial Cohesion for each extracted color.
6. **Perceptual Grouping:** Project the extracted colors into a specialized Hue/Lightness feature space (using the
   "Squint Test" rules to aggressively isolate extreme neutrals, shadows, and highlights). Perform Agglomerative
   Hierarchical Clustering (Ward's Linkage) to merge the extracted fragments down into a few core visual "Families".
7. **Finding the Essence:** Score the final families based on a combined weighting of their Coverage, Cohesion, and
   Chroma to mathematically elect the single true "Essence" color of the image.

---

## Part 3: The Philosophy of Grouping (Finding the Essence)

Once a palette is extracted, the colors must be grouped to find the single, most representative "Essence" of the image.

### 1. The Squint Test (Perceptual Blurring)

The ultimate test of an image's essence is to blur it or squint your eyes.

- **The Psychology:** When human vision loses sharp focus, distinct shades of the same hue (e.g., a slightly darker red
  and a bright red) blend into each other and are perceived as a single, unified color. This optical blending reveals
  the true "Essence" of the image.
- **The Math:** To replicate this, our grouping algorithm must aggressively merge colors that share a hue, allowing
  variations in lightness and chroma to collapse into a single family, just as they do in the human eye.

### 2. The Limits of Hue (The Darkness and Lightness Caveats)

While hue is the dominant factor in "The Squint Test," relying purely on hue angle creates perceptual failures at the
extremes.

- **The Psychology:** A near-black color with a "red" hue angle will never look red to the human eye, even when blurred.
  It simply looks black. The same applies to glaring whites and desaturated greys.
- **The Math:** The feature space used for grouping must dynamically quarantine extreme colors. If a color is too dark
  ($L < 0.15$), too bright ($L > 0.93$), or too neutral ($C < 0.02$), its hue and chroma must be mathematically erased.
  These colors are isolated into a pure lightness dimension, ensuring that shadows, highlights, and true greys group
  only with themselves, keeping the vibrant, colorful families pure.
