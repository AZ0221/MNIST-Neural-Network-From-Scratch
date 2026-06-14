from layers import Parameter

class Sequential:
    """顺序容器：按顺序执行多个层"""
    def __init__(self, *layers):
        self.layers = layers
        # 收集所有参数
        self._parameters = []
        for layer in layers:
            # 遍历层的所有属性，找出 Parameter 实例
            for attr in dir(layer):
                obj = getattr(layer, attr)
                if isinstance(obj, Parameter):
                    self._parameters.append(obj)
    
    def parameters(self):
        """返回所有可训练参数"""
        return self._parameters
    
    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x
    
    def backward(self, grad_output):
        """从后向前依次调用各层的 backward"""
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output)
        return grad_output
    
    def __call__(self, x):
        return self.forward(x)