import torch

class CrossEntropyLoss:
    def forward(self, logits, targets):
        self.logits = logits
        self.targets = targets
        
        # Softmax（数值稳定版）
        logits_max = logits.max(dim=1, keepdim=True)[0]
        exp = torch.exp(logits - logits_max)
        self.probs = exp / exp.sum(dim=1, keepdim=True)
        
        # 交叉熵损失
        batch_size = logits.shape[0]
        correct_probs = self.probs[range(batch_size), targets]
        loss = -torch.log(correct_probs + 1e-8).mean()
        return loss
    
    def backward(self):
        batch_size = self.logits.shape[0]
        grad = self.probs.clone()
        grad[range(batch_size), self.targets] -= 1
        return grad / batch_size