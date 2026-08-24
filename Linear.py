"""线性层"""

import numpy as np

np.random.seed(0)


class Linear:
    def __init__(self, in_features, out_features, bias=True):
        self.in_features = in_features
        self.out_features = out_features

        self.w = np.random.random()
        if bias:
            self.b = 0.0

        self.dw = 0.0
        self.db = 0.0
        self.X = None

    def forward(self, X):
        """前向传播"""
        self.X = X
        return self.w * X + self.b

    def backward(self, dy_pred):
        """反向传播"""
        self.dw = np.sum(dy_pred * self.X)
        self.db = np.sum(dy_pred)
