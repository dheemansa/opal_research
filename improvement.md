## Edge case: small accents vanish on mostly-neutral images

### Symptom
On images with a large uniform neutral background and a small, colorful subject (e.g. `Catppuccin Mocha/04`), the
final palette can collapse to **only the dominant neutral**, with small orange/pink/blue accents disappearing.

### Root cause
The current Accent Shield uses a chroma threshold derived from the **maximum chroma** in the merged palette:

- `ACCENT_CHROMA_THRESHOLD = max(ACCENT_CHROMA_FLOOR, c_max * ACCENT_CHROMA_RATIO)`

If `c_max` comes from a tiny, highly saturated accent, it can raise the threshold enough that other small-but-important
accents are treated as “noise” and get filtered out.

### Proposed improvement (dynamic, context-aware shield)
Compute a “dominant vividness” baseline from **high-coverage** colors only (the structural context), and scale the
shield from that instead of `c_max`.

Example approach:
- Take the merged colors sorted by coverage.
- Compute \(C_{dom}\) as a coverage-weighted mean (or a percentile) of chroma over the top N colors (e.g. N=5–8).
- Use:
  - `ACCENT_CHROMA_THRESHOLD = max(ACCENT_CHROMA_FLOOR, C_dom * ACCENT_CHROMA_RATIO)`
  - or an additive variant: `ACCENT_CHROMA_FLOOR + ACCENT_CHROMA_RATIO * C_dom`

Expected behavior:
- **Muted/neutral images** (low \(C_{dom}\)): keep low-coverage high-chroma accents.
- **Already-vivid images** (high \(C_{dom}\)): suppress tiny colorful specks that are less salient.

### Why this is justified
Human attention depends on **relative salience**: a small vivid accent matters more when the rest of the image is dull,
and matters less when the image is already saturated everywhere.

---

## Edge case: `default.jpeg` should keep more purples + one white highlight

### Symptom
For `/home/dheeman/Pictures/Wallpapers/Default/default.jpeg`, the final palette keeps several major purples but still
drops:
- additional low-coverage purple variants that are perceptually distinct, and
- at least one small white / highlight color that feels salient to humans.

### Observed behavior (current logic)
In the "palette before accent shield" output, many purple-family colors and light highlight colors exist with small but
non-zero coverage (~0.1%–0.6%). After `apply_accent_shield`, only a subset survives.

### Root cause
The Accent Shield has three main keep paths:
- **Structural**: `coverage >= MIN_STRUCTURAL_COVERAGE` (default 2%)
- **Accent**: `coverage >= MIN_ACCENT_COVERAGE` (default 0.1%) and `chroma >= ACCENT_CHROMA_THRESHOLD`
- **Extreme UI anchors**: very pure white/black (tiny chroma) with some minimal presence

This creates two failure modes:
- **Low-coverage moderate-chroma purples** can be filtered out because they are neither structural nor high-chroma
  enough relative to the chosen accent threshold.
- **White-ish highlights** often have low chroma (not "accent") but not *ultra*-low chroma (not "extreme UI"), and
  their coverage is below the structural cutoff, so they fall through all keep conditions.

### Proposed improvements
- **Highlight keeper**: explicitly preserve 1 (or a small number) of high-lightness highlight colors when they have
  meaningful coverage, even if their chroma is moderate. Example rule:
  - keep the best candidate among colors with \(L \ge 0.92\) and `coverage >= 0.1%` (tunable), prioritizing highest
    coverage or best local density.
- **Context-aware accent threshold**: use a dominant chroma baseline \(C_{dom}\) (from high-coverage colors) rather
  than `c_max` (which can be driven by tiny pixels) so that small accents do not suppress each other.
- **Tune thresholds**: after structural changes, tune `MIN_ACCENT_COVERAGE`, `ACCENT_CHROMA_RATIO`, and/or the
  structural cutoff to better match survey-derived expectations for "how many purple variants" humans notice.


