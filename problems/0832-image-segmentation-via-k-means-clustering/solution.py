import numpy as np

def segment_image(image, k: int, max_iters: int = 100):
    """
    Segment an RGB image using K-Means clustering on pixel colors.

    Args:
        image: nested list / array of shape (H, W, 3) with pixel values.
        k: number of clusters.
        max_iters: maximum number of K-Means iterations.

    Returns:
        Segmented image as a nested list of shape (H, W, 3).
    """
    H,W,P = np.array(image).shape
    flatten = np.array(image).reshape(H*W,3)
    centroids = flatten[:k]
    for _ in range(max_iters):
        dis = np.sum((flatten[:, None, :] - centroids[None, :, :])**2, axis=2)
        pointclass = np.argmin(dis, axis=1)
        new_centroid = np.array([np.mean(flatten[pointclass == j], axis=0) if len(flatten[pointclass==j]) > 0 else centroids[j] for j in range(k)])
        if np.array_equal(new_centroid, centroids):
            break
        centroids = new_centroid
    segmented_flat = centroids[pointclass] # (H * W, 3)
    segmented_img = np.round(segmented_flat.reshape(H, W, 3), 4).tolist()
    return segmented_img