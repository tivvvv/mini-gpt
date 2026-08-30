"""线性层"""

import numpy as np

np.random.seed(0)


class Linear:
    def __init__(self, in_features, out_features):
        self.w = np.random.random((in_features, out_features))
        self.b = np.random.random((1, out_features))

        self.dw = 0.0
        self.db = 0.0

        self.X = None

    def forward(self, X):
        """前向传播"""
        self.X = X
        return X @ self.w + self.b

    def backward(self, dy_pred):
        """反向传播"""
        self.dw = self.X.T @ dy_pred
        self.db = np.sum(dy_pred, axis=0, keepdims=True)
