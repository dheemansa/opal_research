import math
from collections import defaultdict

def oklab_to_features_hue_only(L, a, b):
    c = math.sqrt(a**2 + b**2)
    if c < 1e-6:
        return [0.0, 0.0]
    return [a / c, b / c]

def dist_oklab(p1, p2):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(p1, p2)))

def cluster_complete_linkage(indices, palette, threshold=0.17):
    """
    Sub-clusters a group of palette indices using Complete Linkage
    based on their Euclidean distance in full 3D OKLab space.
    """
    groups = [[i] for i in indices]
    
    while True:
        min_d = float('inf')
        merge_pair = None
        
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d_max = 0
                for x in groups[i]:
                    for y in groups[j]:
                        d = dist_oklab(palette[x]["oklab"], palette[y]["oklab"])
                        if d > d_max:
                            d_max = d
                
                if d_max < min_d:
                    min_d = d_max
                    merge_pair = (i, j)
        
        if merge_pair is None or min_d > threshold:
            break
            
        i, j = merge_pair
        groups[i].extend(groups[j])
        groups.pop(j)
        
    return groups

def group_palette_smart_hue_v2(palette: list, initial_threshold=0.30, decay=0.05) -> dict:
    if not palette:
        return {}

    # PASS 1: Hue-Only Agglomerative Clustering (The "Squint Test")
    features = []
    for p in palette:
        L, a, b = p["oklab"]
        features.append(oklab_to_features_hue_only(L, a, b))

    N = len(features)
    if N <= 1:
        initial_groups = {1: [0]}
    else:
        D = len(features[0])
        max_nodes = N * 2 - 1
        dist_matrix = [0.0] * (max_nodes * max_nodes)
        sizes = [1] * max_nodes
        active = [i < N for i in range(max_nodes)]

        for i in range(N):
            i_idx = i * max_nodes
            feat_i = features[i]
            for j in range(i + 1, N):
                feat_j = features[j]
                d2 = sum((feat_i[k] - feat_j[k]) ** 2 for k in range(D))
                d = math.sqrt(d2)
                dist_matrix[i_idx + j] = d
                dist_matrix[j * max_nodes + i] = d

        merge_a = [0] * (N - 1)
        merge_b = [0] * (N - 1)
        Z_dist = [0.0] * (N - 1)

        current_clusters = N

        for step in range(N - 1):
            min_d = float("inf")
            min_u = -1
            min_v = -1

            for i in range(current_clusters):
                if not active[i]:
                    continue
                i_idx = i * max_nodes
                for j in range(i + 1, current_clusters):
                    if not active[j]:
                        continue
                    d = dist_matrix[i_idx + j]
                    if d < min_d:
                        min_d = d
                        min_u = i
                        min_v = j

            s = current_clusters
            u, v = min_u, min_v
            active[s], active[u], active[v] = True, False, False
            sizes[s] = sizes[u] + sizes[v]

            merge_a[step] = min(u, v)
            merge_b[step] = max(u, v)
            Z_dist[step] = min_d

            s_idx, u_idx, v_idx = s * max_nodes, u * max_nodes, v * max_nodes
            su, sv = sizes[u], sizes[v]
            duv = dist_matrix[u_idx + v]

            for k in range(s):
                if not active[k]:
                    continue
                sk = sizes[k]
                duk = dist_matrix[u_idx + k]
                dvk = dist_matrix[v_idx + k]

                val = (
                    (su + sk) * (duk * duk) + (sv + sk) * (dvk * dvk) - sk * (duv * duv)
                ) / (su + sv + sk)
                dsk = math.sqrt(max(0.0, val))
                dist_matrix[s_idx + k] = dsk
                dist_matrix[k * max_nodes + s] = dsk

            current_clusters += 1

        num_nodes = 2 * N - 1
        parent = list(range(num_nodes))
        dist_arr = [0.0] * num_nodes

        for i in range(N - 1):
            u, v = merge_a[i], merge_b[i]
            s = N + i
            parent[u] = parent[v] = s
            dist_arr[s] = Z_dist[i] - 1e-12

        out_labels = [0] * N
        original_parent = parent[:]

        for decay_step in range(6):
            threshold = initial_threshold - (decay_step * decay)
            if threshold <= 0:
                break

            num_unique_labels = 0
            current_label = 1
            root_labels = [0] * num_nodes
            parent = original_parent[:]

            for i in range(N):
                curr = i
                path = []
                while parent[curr] != curr and dist_arr[parent[curr]] <= threshold:
                    path.append(curr)
                    curr = parent[curr]

                for node in path:
                    parent[node] = curr

                if root_labels[curr] == 0:
                    root_labels[curr] = current_label
                    current_label += 1
                    num_unique_labels += 1
                out_labels[i] = root_labels[curr]

            if num_unique_labels > 1:
                break

        initial_groups = defaultdict(list)
        for idx, label in enumerate(out_labels):
            initial_groups[label].append(idx)

    # PASS 2 & 3: The Hybrid Volumetric Split
    final_groups = {}
    next_id = 1

    for label, indices in initial_groups.items():
        # Step A: The Euclidean Split (Catches Pastels, Whites, Shadows)
        euclidean_subgroups = cluster_complete_linkage(indices, palette, threshold=0.17)
        
        # Step B: The Local Relative Chroma Split (Simultaneous Contrast)
        for sub_group in euclidean_subgroups:
            # 1. Find Local Max Chroma
            local_max_c = 0.0
            for idx in sub_group:
                _, a, b = palette[idx]["oklab"]
                c = math.sqrt(a**2 + b**2)
                if c > local_max_c:
                    local_max_c = c
            
            # 2. The Safeguard: Skip splitting if the whole group is dull/grey
            if local_max_c <= 0.06:
                final_groups[next_id] = sub_group
                next_id += 1
                continue
                
            # 3. The Split: Anchor against the local vibrant color
            mud_bucket = []
            color_bucket = []
            
            for idx in sub_group:
                _, a, b = palette[idx]["oklab"]
                c = math.sqrt(a**2 + b**2)
                
                rel_c = c / local_max_c if local_max_c > 0 else 0
                
                # Split at 60% of local maximum vibrancy
                if rel_c < 0.60: 
                    mud_bucket.append(idx)
                else:
                    color_bucket.append(idx)
            
            if mud_bucket:
                final_groups[next_id] = mud_bucket
                next_id += 1
            if color_bucket:
                final_groups[next_id] = color_bucket
                next_id += 1

    return final_groups

def calculate_color_score(color: dict) -> float:
    L, a, b = color["oklab"]
    c = math.sqrt(a**2 + b**2)
    cov = color["coverage"]
    coh = max(color.get("cohesion", 0.0), 0.01)

    if L > 0.87 and c < 0.05:
        return 0.0

    return (((c * min(L, 0.8)) ** 2) * math.sqrt(cov)) * coh

def score_families(palette: list, families: dict) -> dict:
    return {
        label: sum(calculate_color_score(palette[i]) for i in indices)
        for label, indices in families.items()
    }
