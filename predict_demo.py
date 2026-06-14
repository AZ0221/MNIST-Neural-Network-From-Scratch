import torch
import matplotlib.pyplot as plt
from train import model, test_dataset   # 注意：需要先训练好并保存模型参数
# 但是 model 是在 train.py 中定义的，我们最好把模型保存下来。

# 先修改 train.py，在训练结束后保存模型参数：
# torch.save(model.parameters(), 'model_params.pth')  # 这样不行，因为 Parameter 不是标准格式
# 更简单的方法：我们只保存每层的权重和偏置。
# 我们在 train.py 最后添加：
# state_dict = {}
# for i, layer in enumerate(model.layers):
#     if hasattr(layer, 'W'):
#         state_dict[f'layer_{i}_W'] = layer.W.data
#         state_dict[f'layer_{i}_b'] = layer.b.data
# torch.save(state_dict, 'model_state.pth')