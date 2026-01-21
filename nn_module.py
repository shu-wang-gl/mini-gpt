import torch
import torch.nn as nn

"""
为什么不直接写函数，而要继承 nn.Module？
你可能会问：“我直接写 y = w * x + b 不行吗？
”如果不使用 nn.Module，当你模型变复杂时，你会遇到以下麻烦：

1. 手动管理参数（极其痛苦）
在上面的 TinyModel 中，虽然你只写了一行 nn.Linear，
但 nn.Module 在后台帮你自动创建了两个张量：权重 (w) 和 偏置 (b)。
你可以直接用 model.state_dict() 看到它们。
如果没有 nn.Module，你需要手动创建这些张量，并手动确保它们在反向传播时被更新。

2. 无法一键迁移
想象你的模型有 100 层。有 nn.Module： 执行 model.to("cuda")，这 100 层的所有参数全部瞬间移到显卡。
没有 nn.Module： 你需要写一个循环或者手动给 100 个变量挨个改类型

3. 训练/测试模式切换
有些神经网络层（如 Dropout 或 Batch Normalization）在“训练”和“预测”时的行为是不一样的。
model.train()：告诉所有层“现在是学习时间，请随机丢弃一些神经元”。
model.eval()：告诉所有层“现在是考试时间，请全力以赴，不要丢弃任何信息”。
nn.Module 就像一个总开关，按一下，内部所有组件都会自动切换模式。


核心心法
你可以把 nn.Module 理解为一个**“智能收纳盒”**：
__init__ 是往盒子里装工具（买零件）。
forward 是规定这些工具怎么串联使用（组装流水线）。
继承它 是为了让 PyTorch 的优化器（如 Adam, SGD）能一眼看穿盒子里有多少需要调整的螺丝（参数）。

为啥每次输出都不一样

"""
# 1. 定义模型类
class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # nn.Linear 就是 y = wx + b 的封装
        # 1个输入，1个输出
        """
执行 self.layer = nn.Linear(1, 1) 时，PyTorch 会在后台自动生成一个权重 w 和一个偏置 b。
为了保证模型能开始学习，这些参数不能全部为 0（否则神经元会“死掉”），所以 PyTorch 会使用一些随机算法（如 Kaiming 初始化或均匀分布）给它们赋一个随机初值。
第一次运行： 可能是 y = 0.17x + 0.00，输入 1.0 得到 0.17。
第二次运行： 可能是 y = 1.39x + 0.00，输入 1.0 得到 1.39。

场景 A：nn.Linear(3, 1) （多对一）
假设你想预测房价，输入有 3 个特征：[面积, 房间数, 楼层]。公式变为： y = w1 * x1 + w2 * x2 + w3 * x3 + b 这里有 3 个权重 和 1 个偏置。

场景B:nn.Linear(2，3)(多对多)
假设输入有2个特征，你想输出3个特征。这时，系统会准备3组不同的w和b。
第一组算出来得到gh，第二组得到y2，第三组得到 g3
底层逻辑：这其实是一个矩阵乘法。
输入是一个1×2的向量。   
权重是一个2×3的矩阵。
结果是一个1×3的向量。
        """
        self.layer = nn.Linear(1, 1)
        print(f"权重 w: {self.layer.weight.item()}")
        print(f"偏置 b: {self.layer.bias.item()}")
        print(f"w * 1 +b: {self.layer.weight.item() + self.layer.bias.item()}")

    def forward(self, x):
        # 定义数据怎么过
        return self.layer(x)

# 2. 实例化模型
model = TinyModel()

# 3. 喂入一个数据并得到结果
"""
外层 [ ]：代表“组”或“批次”（Batch）。
内层 [ ]：代表具体的“行”或“特征向量”（Feature）。

原因：PyTorch 的模型永远预期输入是“成批”的。
"""
x_input = torch.tensor([[1.0],[2.0]])


"""
1. 运行“钩子” 
(Hooks)PyTorch 允许开发者在计算前后插入一些自定义操作（比如查看中间层的特征图或梯度）。
执行 model(x) 时，它会先检查有没有注册 Pre-forward Hooks 并运行它们。

2. 调用你写的 forward 函数
这是最核心的一步。它会进入你定义的类成员函数中，按照你写的逻辑（比如 F.relu(self.fc1(x))）进行计算。

3. 构建“计算图” (Computation Graph)
这是 nn.Module 最强大的地方。在执行 forward 的过程中，
PyTorch 的 Autograd（自动求导系统） 会在后台偷偷记录下所有的运算步骤：
它会记住：output 是由 x_input 经过 layer（包含 w 和 b）计算出来的。
它会建立起各个变量之间的导数关系。
目的： 当你稍后调用 output.backward() 时，它能顺着这张地图反向找到 $w$ 和 $b$，并算出该如何更新它们。

4. 运行“后置钩子” (Forward Hooks)
计算完成后，它会运行 Forward Hooks，然后返回最终的 output 张量。
"""
output = model(x_input) 

print(f"输入:\n{x_input}")
print(f"预测输出:\n{output}")