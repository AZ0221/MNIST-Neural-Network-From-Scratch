"""
梯度检查工具
用于验证反向传播代码的正确性
"""

import torch
import numpy as np

def grad_check(model, loss_fn, x, y, epsilon=1e-5):
    """
    对模型中所有 Parameter，比较解析梯度（通过 backward 得到）和数值梯度（通过有限差分得到）
    
    参数:
        model: Sequential 实例
        loss_fn: CrossEntropyLoss 实例
        x: 输入数据 (batch, in_features)
        y: 标签 (batch,)
        epsilon: 微小扰动
    
    返回:
        bool: 是否通过检查
    """
    # 1. 前向传播计算 loss
    logits = model(x)
    loss = loss_fn.forward(logits, y)
    
    # 2. 反向传播得到解析梯度
    grad_logits = loss_fn.backward()
    model.backward(grad_logits)
    
    all_passed = True
    
    # 3. 遍历所有 Parameter，检查梯度
    for idx, param in enumerate(model.parameters()):
        if param.grad is None:
            continue
            
        grad_analytic = param.grad.clone()
        grad_numerical = torch.zeros_like(param.data)
        
        # 对每个元素单独计算数值梯度
        original_data = param.data.clone()
        
        # 使用 np.nditer 遍历多维数组的每个元素
        it = np.nditer(param.data, flags=['multi_index'])
        while not it.finished:
            idx_pos = it.multi_index
            old_val = original_data[idx_pos].item()
            
            # 加 epsilon
            param.data[idx_pos] = old_val + epsilon
            logits_plus = model(x)
            loss_plus = loss_fn.forward(logits_plus, y).item()
            
            # 减 epsilon
            param.data[idx_pos] = old_val - epsilon
            logits_minus = model(x)
            loss_minus = loss_fn.forward(logits_minus, y).item()
            
            # 数值梯度 = (loss_plus - loss_minus) / (2*epsilon)
            grad_numerical[idx_pos] = (loss_plus - loss_minus) / (2 * epsilon)
            
            # 恢复原始值
            param.data[idx_pos] = old_val
            it.iternext()
        
        # 比较解析梯度和数值梯度
        diff = torch.abs(grad_analytic - grad_numerical).max().item()
        print(f"参数 {idx} (形状 {tuple(param.data.shape)}) : 最大差异 = {diff:.6e}")
        
        if diff > 1e-4:
            print(f"  WARNING: large difference! Analytical: [{grad_analytic.min():.6e}, {grad_analytic.max():.6e}], Numerical: [{grad_numerical.min():.6e}, {grad_numerical.max():.6e}]")
            all_passed = False
    
    return all_passed