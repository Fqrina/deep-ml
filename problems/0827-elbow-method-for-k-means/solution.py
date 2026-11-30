import numpy as np

def elbow_wcss(X: np.ndarray, k_values: list, max_iters: int = 100) -> list:
    """
    Compute WCSS (inertia) for each k in k_values using K-Means.

    Args:
        X: Data of shape (n_samples, n_features)
        k_values: List of cluster counts to evaluate
        max_iters: Maximum number of Lloyd iterations

    Returns:
        List of WCSS values (rounded to 4 decimals), one per k
    """
    answer = []
    for k in k_values:
        initial_centroids = np.array(X[:k])
        dis = np.sum((X[:, None, :] - initial_centroids[None, :, :])**2, axis=2) #6,2
        cls = np.argmin(dis, axis=1) #6
        for i in range(max_iters):
            new_centroids = np.array([np.mean(X[cls == j], axis=0) if len(X[cls==j]) > 0 else initial_centroids[j] for j in range(k)])
            if np.array_equal(new_centroids, initial_centroids):
                finalcls = np.array([tuple(centroid) for centroid in new_centroids])
                break
            initial_centroids = new_centroids
            dis = np.sum((X[:, None, :] - initial_centroids[None, :, :])**2, axis=2)
            cls = np.argmin(dis, axis=1)
        wcss = np.sum([np.sum((X[cls==j] - new_centroids[j])**2) for j in range(k)])
        answer.append(float(wcss))
    return answer
        
        
