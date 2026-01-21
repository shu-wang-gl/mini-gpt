import torch
import torch.nn as nn

# 1. 定义一个更有深度的小模型
class DeepTinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 隐藏层：把 1 个输入变成 10 个神经元
        self.hidden = nn.Linear(1, 64)
        print(self.hidden.weight.shape)
        # 激活函数：让模型能学会复杂的非线性规律
        self.relu = nn.ReLU()
        # 输出层：把 10 个神经元变回 1 个输出
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        # 流程：输入 -> 隐藏层 -> ReLU -> 输出层
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output(x)
        return x

model = DeepTinyModel()

# 2. 准备数据（我们这次学一个稍微难一点的：y = x^2）
# 虽然只有一层隐藏层，但它也能模拟这种弯曲的函数
x_train = torch.linspace(1, 10, 100).reshape(-1, 1) # 1到10之间取100个点
y_true = x_train ** 2

# 3. 依然是老三样：损失函数、优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01) # Adam 通常比 SGD 聪明点

# 4. 训练循环
for epoch in range(1000):
    y_pred = model(x_train)
    loss = criterion(y_pred, y_true)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# 5. 测试一下
test_val = 6.0
pred_val = model(torch.tensor([[test_val]])).item()
print(f"\n测试输入 {test_val}，预测结果: {pred_val:.4f} (真实 {test_val}^2={test_val**2:.4f})")
