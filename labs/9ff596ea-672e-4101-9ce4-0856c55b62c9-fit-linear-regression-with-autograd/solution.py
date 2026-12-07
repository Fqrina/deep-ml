# --- cell 1 ---
import torch
import numpy as np


def fit_linear_regression(X, y, lr=0.1, steps=500):
    """Fit y ~= X @ w + b with full-batch GD using only autograd.

    Args:
        X: Float tensor (N, D)
        y: Float tensor (N,) or (N, 1)
        lr: learning rate
        steps: number of gradient descent iterations

    Returns:
        w: Float tensor (D,) learned weights (no grad)
        b: Float tensor scalar learned bias (no grad)
    """
    X = torch.as_tensor(X)
    y = torch.as_tensor(y).reshape(-1)
    w = torch.ones(len(X[0]), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    for epoch in range(steps):
        y_pred = X@w + b
        loss = ((y_pred - y)**2).mean()
        loss.backward()
        with torch.no_grad():
            w -= lr*w.grad
            b -= lr*b.grad
        b.grad.zero_()
        w.grad.zero_()
    return w.detach(), b.detach()