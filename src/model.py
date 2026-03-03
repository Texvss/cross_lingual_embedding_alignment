import numpy as np
from sklearn.linear_model import LinearRegression

def fit_linear_mapping(X_train, Y_train):
    mapping = LinearRegression(fit_intercept=False).fit(X_train, Y_train)
    return mapping


def learn_transform(X_train, Y_train):
    M = np.dot(np.asarray(X_train, dtype=float).T, np.asarray(Y_train, dtype=float))
    U, vec, V_transpose = np.linalg.svd(M, full_matrices=False)
    W_ast = np.dot(U, V_transpose)
    return W_ast