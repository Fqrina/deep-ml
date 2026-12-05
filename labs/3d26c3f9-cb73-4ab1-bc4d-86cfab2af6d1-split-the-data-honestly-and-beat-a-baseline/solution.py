# --- cell 1 ---
import numpy as np


def split_and_baseline(X, y, train_frac, val_frac, test_frac, seed):
    n = len(X)
    valcount = int(val_frac * n)
    testcount = int(test_frac * n)
    traincount = n - valcount - testcount
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    trainidx = indices[:traincount]
    validx = indices[traincount:traincount+valcount]
    testidx = indices[traincount+valcount:]
    
    x_train, y_train = X[trainidx], y[trainidx]
    x_test = X[testidx]
    x_train_b = np.column_stack([np.ones(len(x_train)), x_train]) 
    x_test_b = np.column_stack([np.ones(len(x_test)), x_test])
    
    delta = np.linalg.pinv(x_train_b.T @ x_train_b) @ x_train_b.T @ y_train
    test_predictions = x_test_b @ delta
    
    return test_predictions, trainidx, validx, testidx