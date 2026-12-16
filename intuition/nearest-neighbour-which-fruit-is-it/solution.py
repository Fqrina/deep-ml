import numpy as np
def classify(point, known_points, labels):
    point = np.asarray(point)
    known_points = np.asarray(known_points)
    labels = np.asarray(labels)
    dis = np.sum((known_points - point)**2, axis=1)**0.5
    closest = np.argmin(dis)
    return labels[closest]
