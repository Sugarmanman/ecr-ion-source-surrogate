import torch
import torch.nn as nn

class PINN_ECR(nn.Module):
    """
    物理信息神经网络，输入为 [P_mw, p_gas, t]（已归一化），
    输出为 [ne, nHp, nH2p, nH3p, Te]（对数空间）。
    """
    def __init__(self, input_dim=3, output_dim=5, hidden_layers=[128, 128, 128, 128]):
        super().__init__()
        layers = [input_dim] + hidden_layers + [output_dim]
        self.linears = nn.ModuleList()
        for i in range(len(layers)-1):
            self.linears.append(nn.Linear(layers[i], layers[i+1]))
        self.activation = nn.Tanh()
        # 权重初始化
        for lin in self.linears:
            nn.init.xavier_normal_(lin.weight)

    def forward(self, x):
        # x: [batch, 3] (P_norm, p_norm, t_norm)
        for i, lin in enumerate(self.linears[:-1]):
            x = self.activation(lin(x))
        x = self.linears[-1](x)  # 最后一层无激活，输出任意实数
        return x