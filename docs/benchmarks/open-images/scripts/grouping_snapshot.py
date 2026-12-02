"""Benchmark grouping arithmetic, without ComfyUI interruption handling."""

import numpy as np


def group_images(encoded, threshold):
    if not encoded:
        return []
    vectors = np.stack([item[2] for item in encoded])
    centroids = np.empty_like(vectors)
    sums = np.empty_like(vectors)
    groups = []
    for i, vector in enumerate(vectors):
        if groups:
            scores = np.einsum("ij,j->i", centroids[:len(groups)], vector)
            best = int(scores.argmax())
            if scores[best] >= threshold:
                groups[best].append(i)
                sums[best] += vector
                centroids[best] = sums[best] / np.linalg.norm(sums[best])
                continue
        next_group = len(groups)
        centroids[next_group] = sums[next_group] = vector
        groups.append([i])
    clusters = sorted((group for group in groups if len(group) > 1), key=lambda group: (-len(group), group[0]))
    result = [(f"Theme {i:02d}", members) for i, members in enumerate(clusters, 1)]
    isolated = [group[0] for group in groups if len(group) == 1]
    if isolated:
        result.append(("Unmatched", isolated))
    return result
