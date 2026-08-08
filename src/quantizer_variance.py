import numpy as np
import heapq
import math

JND_THRESHOLD = 0.02
JND_VAR = JND_THRESHOLD**2

class VarianceBox:
    def __init__(self, pixels, mode="standard"):
        # pixels shape: (N, 4) -> L, a, b, original_index
        self.pixels = pixels
        self.count = len(pixels)
        self.mode = mode

        if self.count <= 1:
            self.variance = np.zeros(3)
            self.total_variance = 0
            self.max_var_axis = 0
        else:
            # Calculate variance along L, a, b axes ONLY
            color_pixels = pixels[:, :3]
            self.variance = np.var(color_pixels, axis=0)

            # --- YOUR RULE: Relax variance under 1 JND to 0 ---
            self.variance[self.variance < JND_VAR] = 0.0

            self.total_variance = np.sum(self.variance)
            self.max_var_axis = np.argmax(self.variance)

        # Priority calculations based on mode
        if mode == "standard":
            self.priority = self.variance[self.max_var_axis] * self.count
        elif mode == "log_count":
            self.priority = self.variance[self.max_var_axis] * np.log1p(self.count)
        elif mode == "sqrt_count":
            self.priority = self.variance[self.max_var_axis] * np.sqrt(self.count)
        else:
            self.priority = self.variance[self.max_var_axis] * self.count

        # Medoid calculation for final extraction
        if self.count > 0:
            color_pixels = pixels[:, :3]
            mean_oklab = np.mean(color_pixels, axis=0)
            distances = np.linalg.norm(color_pixels - mean_oklab, axis=1)
            medoid_idx = np.argmin(distances)
            self.medoid_oklab = color_pixels[medoid_idx]
        else:
            self.medoid_oklab = np.zeros(3)

    def __lt__(self, other):
        # Reverse the less-than comparison to create a max-heap
        return self.priority > other.priority

    def split(self):
        axis = self.max_var_axis

        # Sort pixels along the axis with the highest variance
        sorted_indices = np.argsort(self.pixels[:, axis])
        sorted_pixels = self.pixels[sorted_indices]
        axis_vals = sorted_pixels[:, axis]

        # --- YOUR RULE: Cut so that variance of resultant 2 boxes is minimum ---
        cum_sum = np.cumsum(axis_vals)
        cum_sq_sum = np.cumsum(axis_vals**2)

        total_sum = cum_sum[-1]
        total_sq_sum = cum_sq_sum[-1]
        n = self.count

        # Vectorized calculation for every split point from index 1 to n-1
        left_sum = cum_sum[:-1]
        left_sq_sum = cum_sq_sum[:-1]
        left_count = np.arange(1, n)

        right_sum = total_sum - left_sum
        right_sq_sum = total_sq_sum - left_sq_sum
        right_count = n - left_count

        # Calculate WCSS for left side and right side
        wcss_left = left_sq_sum - (left_sum**2) / left_count
        wcss_right = right_sq_sum - (right_sum**2) / right_count
        wcss_total = wcss_left + wcss_right

        # Find the index that strictly minimizes the combined variance
        best_split_idx = np.argmin(wcss_total) + 1

        return VarianceBox(sorted_pixels[:best_split_idx], mode=self.mode), VarianceBox(
            sorted_pixels[best_split_idx:], mode=self.mode
        )


def optimal_variance_quantize(oklab_pixels_4d, num_colors=256, mode="standard"):
    if len(oklab_pixels_4d) == 0:
        return []

    initial_box = VarianceBox(oklab_pixels_4d, mode=mode)
    heap = [initial_box]
    boxes = []

    heapq.heapify(heap)

    while len(boxes) + len(heap) < num_colors:
        # If the top box has 0 priority (all axes < 1 JND variance), move it to finished boxes
        while heap and heap[0].priority <= 0:
            boxes.append(heapq.heappop(heap))

        if not heap:
            break  # Every remaining box has effective 0 variance

        box_to_split = heapq.heappop(heap)
        box1, box2 = box_to_split.split()

        heapq.heappush(heap, box1)
        heapq.heappush(heap, box2)

    boxes.extend(heap)

    # Compile the final palette
    total_pixels = len(oklab_pixels_4d)
    palette_data = []

    for box in boxes:
        if box.count > 0:
            pixel_indices = box.pixels[:, 3].astype(int)
        else:
            pixel_indices = np.array([], dtype=int)

        palette_data.append(
            {
                "oklab": box.medoid_oklab,
                "coverage": box.count / total_pixels,
                "count": box.count,
                "pixel_indices": pixel_indices,
            }
        )

    return palette_data
