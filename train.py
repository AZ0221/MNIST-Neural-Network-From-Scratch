"""
神经网络训练主程序
从零实现的全连接神经网络，在 MNIST 手写数字数据集上训练
"""

import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from layers import Linear, ReLU
from model import Sequential
from loss import CrossEntropyLoss
from optimizer import SGD


# ==================== 数据加载模块 ====================

def get_batches(dataset, batch_size, shuffle=True):
    """
    手动实现批次生成器
    参数:
        dataset: PyTorch Dataset 对象
        batch_size: 每个批次的大小
        shuffle: 是否打乱数据顺序
    返回:
        生成 (x_batch, y_batch) 元组，x_batch 形状 (batch, 784)，y_batch 形状 (batch,)
    """
    indices = list(range(len(dataset)))
    if shuffle:
        import random
        random.shuffle(indices)
    
    for i in range(0, len(indices), batch_size):
        batch_indices = indices[i:i+batch_size]
        images = []
        labels = []
        for idx in batch_indices:
            img, label = dataset[idx]
            # 将 28x28 的图片展平成 784 维向量
            # img 形状是 (1, 28, 28)，view(-1) 后变成 (784,)
            images.append(img.view(-1))
            labels.append(label)
        x_batch = torch.stack(images)      # (batch, 784)
        y_batch = torch.tensor(labels)     # (batch,)
        yield x_batch, y_batch


def evaluate(model, dataset, batch_size=64):
    """
    评估模型在数据集上的准确率
    参数:
        model: Sequential 模型实例
        dataset: 测试集或验证集
        batch_size: 批次大小
    返回:
        accuracy: 准确率（0~1 之间的浮点数）
    """
    correct = 0
    total = 0
    # 不需要计算梯度，节省内存和计算
    with torch.no_grad():
        for x_batch, y_batch in get_batches(dataset, batch_size, shuffle=False):
            logits = model(x_batch)           # 前向传播
            pred = logits.argmax(dim=1)       # 取概率最大的类别
            correct += (pred == y_batch).sum().item()
            total += len(y_batch)
    return correct / total


# ==================== 加载 MNIST 数据集 ====================

print("正在加载 MNIST 数据集...")
transform = transforms.ToTensor()   # 将 PIL 图片转为 [0,1] 的张量

# 训练集（60000 张图片）
train_dataset = torchvision.datasets.MNIST(
    root='./data', 
    train=True, 
    download=True, 
    transform=transform
)

# 测试集（10000 张图片）
test_dataset = torchvision.datasets.MNIST(
    root='./data', 
    train=False, 
    download=True, 
    transform=transform
)

print(f"训练集大小: {len(train_dataset)} 张图片")
print(f"测试集大小: {len(test_dataset)} 张图片")


# ==================== 构建模型 ====================

# 网络结构: 输入层(784) -> 隐藏层1(256) -> ReLU -> 隐藏层2(128) -> ReLU -> 输出层(10)
# 总参数量: 784*256 + 256 + 256*128 + 128 + 128*10 + 10 ≈ 269,000
model = Sequential(
    Linear(784, 256),   # 第一层：输入 784 维，输出 256 维
    ReLU(),              # ReLU 激活函数
    Linear(256, 128),   # 第二层：256 -> 128
    ReLU(),              # ReLU 激活函数
    Linear(128, 10)     # 输出层：128 -> 10（10 个数字类别）
)

# 损失函数：交叉熵（自带 Softmax）
criterion = CrossEntropyLoss()

# 优化器：SGD，学习率 0.01，可选 L2 正则化（weight_decay=0.0001）
# 如果想使用 L2 正则化，把 weight_decay 改成 0.0001 即可
optimizer = SGD(model.parameters(), lr=0.01, weight_decay=0.0)


# ==================== 训练配置 ====================

batch_size = 64      # 每个批次 64 张图片
epochs = 12           # 训练 5 轮（5 个 epoch）


# ==================== 记录训练数据 ====================

losses = []          # 每个 epoch 的平均损失
train_accs = []      # 每个 epoch 的训练集准确率
test_accs = []       # 每个 epoch 的测试集准确率


# ==================== 开始训练 ====================

print("\n" + "="*50)
print("开始训练...")
print("="*50)

for epoch in range(epochs):
    total_loss = 0
    num_batches = 0
    
    # 训练一个 epoch
    for x_batch, y_batch in get_batches(train_dataset, batch_size, shuffle=True):
        # 1. 前向传播
        logits = model(x_batch)
        loss = criterion.forward(logits, y_batch)
        total_loss += loss.item()
        num_batches += 1
        
        # 2. 反向传播
        grad_logits = criterion.backward()   # 损失对 logits 的梯度
        model.backward(grad_logits)          # 逐层反向传播，计算各层参数梯度
        
        # 3. 更新参数
        optimizer.step()                     # 用梯度更新权重
        optimizer.zero_grad()                # 清除梯度，准备下一轮
    
    # 计算本 epoch 的平均损失
    avg_loss = total_loss / num_batches
    
    # 评估训练集和测试集准确率
    train_acc = evaluate(model, train_dataset, batch_size)
    test_acc = evaluate(model, test_dataset, batch_size)
    
    # 记录数据
    losses.append(avg_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)
    
    # 打印进度
    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")


# ==================== 训练完成 ====================

print("\n" + "="*50)
print(f"训练完成！最终测试集准确率: {test_accs[-1]:.4f} ({test_accs[-1]*100:.2f}%)")
print("="*50)


# ==================== 绘制训练曲线 ====================

print("\n正在绘制训练曲线...")

plt.figure(figsize=(12, 4))

# 左图：损失曲线
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs+1), losses, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Training Loss Curve', fontsize=14)
plt.legend(['Training Loss'], loc='upper right')
plt.grid(True, alpha=0.3)

# 右图：准确率曲线
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs+1), train_accs, marker='s', linestyle='-', color='g', linewidth=2, markersize=8, label='Train Accuracy')
plt.plot(range(1, epochs+1), test_accs, marker='^', linestyle='-', color='r', linewidth=2, markersize=8, label='Test Accuracy')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Accuracy Curves', fontsize=14)
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
plt.show()

print("训练曲线已保存为 training_curves.png")


# ==================== 预测演示（可选） ====================

print("\n正在生成预测演示图...")

# 随机挑选 9 张测试集图片进行预测
num_samples = 9
fig, axes = plt.subplots(3, 3, figsize=(6, 6))
axes = axes.flat

for i in range(num_samples):
    # 随机选一张测试图片
    idx = torch.randint(len(test_dataset), (1,)).item()
    img, true_label = test_dataset[idx]
    
    # 展平并预测
    x = img.view(1, -1)   # (1, 784)
    logits = model(x)
    pred = logits.argmax(dim=1).item()
    
    # 显示图片
    axes[i].imshow(img.squeeze(), cmap='gray')
    axes[i].set_title(f'True:{true_label} Pred:{pred}', fontsize=10)
    axes[i].axis('off')

plt.tight_layout()
plt.savefig('prediction_demo.png', dpi=150, bbox_inches='tight')
plt.show()

print("预测演示图已保存为 prediction_demo.png")
print("\n🎉 全部完成！")
# 演示预测
num_samples = 9
fig, axes = plt.subplots(3, 3, figsize=(6,6))
for i, ax in enumerate(axes.flat):
    # 随机选一张测试图片
    idx = torch.randint(len(test_dataset), (1,)).item()
    img, true_label = test_dataset[idx]
    # 展平并预测
    x = img.view(1, -1)   # (1, 784)
    logits = model(x)
    pred = logits.argmax(dim=1).item()
    # 显示图片 (28,28)
    ax.imshow(img.squeeze(), cmap='gray')
    ax.set_title(f'True:{true_label} Pred:{pred}')
    ax.axis('off')
plt.tight_layout()
plt.savefig('prediction_demo.png')
plt.show()