"""SGD 优化器"""


class SGD:
    def __init__(self, model, lr=0.01, lr_b=0.1):
        self.model = model
        self.lr = lr
        self.lr_b = lr_b

    def step(self):
        """梯度下降"""
        self.model.w -= self.lr * self.model.dw
        self.model.b -= self.lr_b * self.model.db

    def zero_grad(self):
        """梯度清零"""
        self.model.dw = 0.0
        self.model.db = 0.0
