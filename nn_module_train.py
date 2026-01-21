import torch
import torch.nn as nn

# 1. 定义模型 (和你之前的一样)
class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def forward(self, x):
        return self.layer(x)

model = TinyModel()

# 2. 定义“标准答案”生成器 (y = 2x)
# 我们准备一些数据：x 是 1到4，y 是 2到8
x_train = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y_true  = torch.tensor([[2.0], [4.0], [6.0], [8.0]])

# 3. 定义工具人
# 损失函数：计算预测值和真实值的差距 (Mean Squared Error) 均方误差
criterion = nn.MSELoss() 
# 优化器：负责修改 w 和 b。lr 是学习率，代表每次迈多大的步子
"""
新参数= 旧参数 - lr * 梯度(方向)

Gradient (梯度): 是一组和参数形状一样的数字。它告诉你：“为了减小 Loss，每一个参数（$w$ 和 $b$）应该往哪边走，走多远。”

当我们执行 loss.backward() 时，PyTorch 会为模型中的每一个参数计算偏导数：
$w$ 的梯度： 如果稍微增加 $w$，Loss 会变大还是变小？
$b$ 的梯度： 如果稍微增加 $b$，Loss 会变大还是变小？

如果你离正确答案非常远，梯度往往会很大（比如 50.0）；当你快接近正确答案时，梯度会变得非常小（比如 0.0001）。
"""
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

print("--- 训练前 ---")
print(f"初始参数: w={model.layer.weight.item():.4f}, b={model.layer.bias.item():.4f}")

# 4. 训练循环 (跑 500 次)
for epoch in range(500):
    # 第一步：前向传播（算出当前的预测值）
    y_pred = model(x_train)

    # 第二步：计算损失（看看离正确答案差多远）
    loss = criterion(y_pred, y_true)
    print(f"第 {epoch+1} 次训练, 损失(误差): {loss.item():.4f}")

    # 第三步：反向传播（PyTorch 自动计算梯度/改进方向）
    optimizer.zero_grad() # 先把之前的记录清空

    """
继承了 nn.Module，PyTorch 记录了 output 是怎么算出来的。这一步它会自动计算：“如果我想让 loss 变小，w 应该增加还是减少？”
1. 自动微分（Auto-differentiation）
它会利用数学中的链式法则（Chain Rule），从 loss 开始，沿着刚才 forward 时的计算路径倒着往回走。

2. 填充 .grad 属性
它把计算出来的结果（即梯度），分别存入对应参数张量的 .grad 属性中。
    """
    loss.backward()      # 顺着计算图往回找，算出 w 和 b 该怎么改
    print(f"Backward 后的梯度: {model.layer.weight.grad.item():.4f}, {model.layer.bias.grad.item():.4f}") 

    # 第四步：更新参数（优化器动手修改 w 和 b）
    """
    优化器看了一眼 backward 算出来的建议，然后真正去修改 model.layer.weight 和 bias 的值。

在 PyTorch中，每个参数Tensor 内部都有一个隐藏的属性叫.grad(梯度）。
，初始状态：w.grad是空的(None)。
执行1oss.backward(）后：PyTorch的自动求导引擎会计算出误差对w的影响，并将结果填入 w.grad 中。
也就是说，1oss.backward(）负责把“改多少”的建议写在参数的口袋里，而optimizer.step()负责去翻这些口袋。

我们可以梳理一下这几行代码是如何“接头”的：
1. optimizer =SGD(model.parameters()，lr=0.01) 
·接头动作：优化器拿到了所有参数的引用（内存地址）。它现在盯着这些w和b。
2.loss.backward()接头动作：算命先生(Autograd）顺着计算图往回走，算出每个参数该往哪挪。
结果：model.layer.weight.grad里面现在存了一个数字（比如-2.0）。
3.optimizer.step()
·接头动作：优化器不需要看loss，它直接去看model.layer.weight.grad。
结果：它发现梯度是-2.0，于是根据公式修改 w：w=W一0.01x（一2.0)。
    """

    print(f"优化前的值: {model.layer.weight.item():.10f}, {model.layer.bias.item():.10f}") 
    optimizer.step()
    print(f"优化后的值: {model.layer.weight.item():.10f}, {model.layer.bias.item():.10f}") 


    if (epoch + 1) % 100 == 0:
        print(f"第 {epoch+1} 次训练, 损失(误差): {loss.item():.4f}")




print("\n--- 训练后 ---")
print(f"最终参数: w={model.layer.weight.item():.4f}, b={model.layer.bias.item():.4f}")

# 5. 测试一下
test_x = torch.tensor([[10.0]])
print(f"预测输入 10.0 的结果: {model(test_x).item():.4f} (目标是 20.0)")