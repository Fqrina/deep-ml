import numpy as np

def cramers_rule(A, b):
    if np.linalg.det(A) == 0:
        return -1
    ls = []
    Anp = np.asarray(A)
    det = np.linalg.det(Anp)
    b = np.asarray(b)
    for i in range(len(A)):
        Anp = np.asarray(A)
        Anp[:, i] = b
        ls.append(np.linalg.det(Anp))
    return ls/det