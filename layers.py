import torch
import math

class Parameter:
    """可训练参数包装类"""
    def __init__(self, data):
        self.data = data
        self.grad = None

class Linear:
    def __init__(self, in_features, out_features):
        # He初始化，使用 Parameter 包装
        self.W = Parameter(torch.randn(in_features, out_features) * math.sqrt(2.0 / in_features))
        self.b = Parameter(torch.zeros(out_features))
        self.x = None
        
    def forward(self, x):
        self.x = x
        return x @ self.W.data + self.b.data
    
    def backward(self, grad_out):
        # 保存梯度到 Parameter 对象
        self.W.grad = self.x.T @ grad_out
        self.b.grad = grad_out.sum(0)
        # 返回给上一层的梯度
        return grad_out @ self.W.data.T

class ReLU:
    def __init__(self):
        self.mask = None
        
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask.float()
    
    def backward(self, grad_out):
        return grad_out * self.mask.float()