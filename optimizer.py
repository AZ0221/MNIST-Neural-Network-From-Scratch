"""
优化器模块 - 实现 SGD 优化器（支持 L2 正则化）
"""

class SGD:
    """
    随机梯度下降优化器（Stochastic Gradient Descent）
    支持可选的 L2 正则化（权重衰减）
    """
    def __init__(self, parameters, lr=0.01, weight_decay=0.0):
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay
    
    def step(self):
        for p in self.parameters:
            if hasattr(p, 'grad') and p.grad is not None:
                grad = p.grad
                if self.weight_decay != 0:
                    grad = p.grad + self.weight_decay * p.data
                p.data -= self.lr * grad
    
    def zero_grad(self):
        for p in self.parameters:
            if hasattr(p, 'grad'):
                p.grad = None