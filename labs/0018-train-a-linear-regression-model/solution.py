# --- cell 1 ---
import numpy as np

def train(X, y, W, b):
    """
    Train linear regression weights on standardized data.
    
    Args:
        X: numpy array of shape (n_samples, n_features) -- standardized features
        y: numpy array of shape (n_samples,) -- standardized targets
        W: numpy array of shape (n_features,) -- initial random weights
        b: float -- initial bias (0.0)
    
    Returns:
        W: numpy array of shape (n_features,) -- trained weights
        b: float -- trained bias
    """
    x_b = np.column_stack([np.ones(len(X)), X])
    delta = np.linalg.pinv(x_b.T @ x_b) @ x_b.T @ y
    W = delta[1:]
    b = delta[0]
    return W, float(b)