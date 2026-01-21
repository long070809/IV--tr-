import torch
import torch.nn as nn
import torch.optim as optim
from botorch.models.model import Model
from botorch.posteriors import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
from torch.utils.data import TensorDataset, DataLoader


# 定义单个微型网络
class SimpleNet(nn.Module):
    def __init__(self, input_dim):
        super(SimpleNet, self).__init__()
        # 针对小样本设计的小型网络，防止过拟合
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),  # Tanh 在回归任务中往往比 ReLU 更平滑
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


# 定义集成代理模型 (Deep Ensemble)
class EnsembleSurrogate(Model):
    def __init__(self, train_X, train_Y, num_models=5, num_epochs=100, lr=0.01):
        super().__init__()
        self.train_X = train_X
        self.train_Y = train_Y
        self.input_dim = train_X.shape[-1]
        self.num_models = num_models
        self.models = nn.ModuleList([SimpleNet(self.input_dim) for _ in range(num_models)])
        self.num_epochs = num_epochs
        self.lr = lr

        # 自动开始训练
        self._train_ensemble()

    def _train_ensemble(self):
        """训练所有子模型"""
        device = self.train_X.device
        dataset = TensorDataset(self.train_X, self.train_Y)
        # 全量 Batch 训练 (因为样本通常 < 1000)
        loader = DataLoader(dataset, batch_size=len(self.train_X), shuffle=True)

        for i, model in enumerate(self.models):
            model.to(device)
            model.train()
            optimizer = optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)  # L2 正则化很重要
            loss_fn = nn.MSELoss()

            # 简单的训练循环
            for epoch in range(self.num_epochs):
                for batch_x, batch_y in loader:
                    optimizer.zero_grad()
                    pred = model(batch_x)
                    loss = loss_fn(pred, batch_y)
                    loss.backward()
                    optimizer.step()

    def posterior(self, X):
        """
        计算后验分布。
        Mean = E[models]
        Var = Var[models] + Data_Noise
        """
        self.eval()
        preds = []
        with torch.no_grad():
            for model in self.models:
                # model output: [Batch, 1]
                preds.append(model(X))

        # Stack: [Num_Models, Batch, 1]
        preds_stack = torch.stack(preds)

        # 计算均值和方差
        mean = preds_stack.mean(dim=0)  # [Batch, 1]

        # 认知不确定性 (Epistemic Uncertainty)
        var = preds_stack.var(dim=0)  # [Batch, 1]

        # 添加一点观测噪声 (Aleatoric Uncertainty) 以保持数值稳定性
        var = var + 1e-4

        # 构造 Botorch 能识别的多元高斯分布
        # 注意：LogEI 需要协方差矩阵，这里我们假设样本间独立，使用对角阵
        covar = torch.diag_embed(var.squeeze(-1))

        dist = MultivariateNormal(mean.squeeze(-1), covar)
        return GPyTorchPosterior(dist)

    @property
    def num_outputs(self):
        return 1


def create_ann_model(train_X, train_Y, **kwargs):
    """工厂函数，替换 create_gp_model"""
    # 归一化 Y (这对神经网络训练至关重要)
    y_mean = train_Y.mean()
    y_std = train_Y.std() + 1e-6
    train_Y_norm = (train_Y - y_mean) / y_std

    model = EnsembleSurrogate(train_X, train_Y_norm)

    # 我们把归一化参数挂在模型上，方便后续还原（虽然 LogEI 其实只看相对值）
    model.y_mean = y_mean
    model.y_std = y_std

    return model