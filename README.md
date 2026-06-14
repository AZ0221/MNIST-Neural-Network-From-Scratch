```markdown
# 从零实现神经网络 - MNIST 手写数字识别

本项目完全手写实现了一个多层感知机（MLP），不依赖任何深度学习框架的自动求导功能，仅使用 NumPy 和 PyTorch（仅用于张量运算和数据加载）。

## ✨ 项目亮点

- 从零实现：手动编写前向传播、反向传播、SGD 优化器，没有任何 `backward()` 调用
- 数学验证：实现了梯度检查功能，确保反向传播代码正确无误（误差 < 1e-6）
- 工业级效果：在 MNIST 测试集上达到96.20%的准确率
- 可视化：提供训练损失曲线、准确率曲线以及模型预测结果图

## 📁 文件结构

```
.
├── layers.py          # 全连接层、ReLU激活函数
├── loss.py            # 交叉熵损失函数（含Softmax）
├── model.py           # Sequential容器
├── optimizer.py       # SGD优化器（支持L2正则化）
├── utils.py           # 梯度检查工具
├── train.py           # 训练主程序
├── requirements.txt   # 依赖库
├── README.md          # 项目说明
└── results/           # 结果图片
    ├── training_curves.png
    └── prediction_demo.png
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行训练

```bash
python train.py
```

训练过程中会自动：
- 下载 MNIST 数据集（首次运行）
- 显示每个 epoch 的损失和准确率
- 训练结束后生成训练曲线图和预测演示图

## 📊 结果展示

训练 12 个 epoch 后，测试集准确率达到 96.20%。

### 训练曲线
下图展示了训练过程中损失值和准确率的变化趋势：

![训练曲线](results/training_curves.png)

### 预测样例
从测试集中随机抽取 9 张图片，展示模型的预测结果（绿色为正确，红色为错误）：

![预测演示](results/prediction_demo.png)

## 🛠️ 技术细节

### 网络结构
```
输入层: 784 (28x28 像素)
隐藏层1: 256 神经元 + ReLU
隐藏层2: 128 神经元 + ReLU
输出层: 10 神经元 (对应 0-9 个数字)
总参数量: 约 269,000
```

### 核心实现

| 模块 | 实现方式 | 关键代码位置 |
|------|---------|-------------|
| 全连接层 | `y = x @ W + b` | `layers.py` - `Linear` 类 |
| ReLU激活 | `max(0, x)` | `layers.py` - `ReLU` 类 |
| 交叉熵损失 | `-log(softmax(x)[target])` | `loss.py` - `CrossEntropyLoss` 类 |
| SGD优化器 | `w = w - lr * grad` | `optimizer.py` - `SGD` 类 |
| 梯度检查 | 数值微分 vs 解析梯度 | `utils.py` - `grad_check` 函数 |

### 反向传播公式（手写验证）

Linear 层：
- `grad_W = x.T @ grad_output`
- `grad_b = sum(grad_output, dim=0)`
- `grad_input = grad_output @ W.T`

ReLU 层：
- `grad_input = grad_output * (x > 0)`

交叉熵 + Softmax：
- `grad_logits = probs - one_hot(targets)`
- 随后除以 batch_size 取平均

## 📈 超参数配置

| 参数 | 值 |
|------|-----|
| 优化器 | SGD |
| 学习率 | 0.1 |
| 批次大小 | 64 |
| 训练轮数 | 12 |
| 权重初始化 | He 初始化 |
| 损失函数 | 交叉熵 |

## 🔧 环境要求

- Python 3.8 或更高版本
- PyTorch 1.13+（仅用于数据加载和基础张量运算）
- torchvision（MNIST 数据集）
- NumPy
- Matplotlib

## 🧪 验证方法

### 梯度检查
项目包含梯度检查功能，通过数值微分验证反向传播的正确性：
```python
from utils import grad_check
grad_check(model, loss_fn, x_batch, y_batch)
```
输出示例：
```
参数 0 (形状 torch.Size([784, 256])) : 最大差异 = 2.34e-07
参数 1 (形状 torch.Size([256])) : 最大差异 = 1.89e-07
梯度检查通过！
```

## 📝 学习收获

通过这个项目，我深入理解了：
1. 神经网络反向传播的数学原理
2. 交叉熵损失与 Softmax 的梯度推导
3. 梯度检查作为调试工具的重要性
4. He 初始化对训练稳定性的影响
5. 从零搭建训练框架的工程能力

## 🚧 待改进方向

- [ ] 添加 Dropout 层防止过拟合
- [ ] 实现 Adam 优化器
- [ ] 支持卷积层（CNN）
- [ ] 模型保存与加载功能
- [ ] 添加 TensorBoard 可视化

## 📧 联系方式
azzhou0221@gmail.com
如有问题或建议，欢迎联系。

---

项目完成时间：2026年5月31日  
参考资源：CS231n 课程、开源社区梯度检查实现