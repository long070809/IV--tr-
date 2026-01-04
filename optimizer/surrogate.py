# -*- coding: utf-8 -*-
"""
[Surrogate Model] 代理模型模块
核心功能：
1. 构建高斯过程 (GP) 模型。
2. 自动处理数据标准化 (Standardize)。
3. 应用 Input Warping (Warp) 解决非平稳性问题。
4. 训练超参数 (fit_gpytorch_mll)。
"""
import torch
from botorch.models import SingleTaskGP
# [关键修改] InputWarping -> Warp
from botorch.models.transforms import Standardize, Warp
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch import fit_gpytorch_mll
from config.turbo_settings import DEVICE, DTYPE


def create_gp_model(train_x, train_y, use_warping=True):
    """
    构建并训练一个 GP 模型
    Args:
        train_x: (n, d) 归一化后的参数
        train_y: (n, 1) 对应的 Loss 值
        use_warping: 是否开启输入空间扭曲 (推荐 True)
    Returns:
        model: 训练好的 BoTorch 模型
    """
    # 1. 确保数据在正确的设备和类型上
    train_x = train_x.to(device=DEVICE, dtype=DTYPE)
    train_y = train_y.to(device=DEVICE, dtype=DTYPE)

    # 2. 定义变换层
    # Outcome Transform: 标准化 Y (均值0，方差1)，这对 GP 收敛至关重要
    outcome_transform = Standardize(m=train_y.shape[-1])

    # Input Transform: Kumaraswamy Warping (解决非平稳性)
    input_transform = None
    if use_warping:
        # 对所有输入维度应用 Warping
        # indices = list(range(train_x.shape[-1]))
        input_transform = Warp(indices=list(range(train_x.shape[-1])))

    # 3. 构建模型 (Single Task GP)
    # 这里的 input_transform 和 outcome_transform 会自动处理数据的预处理和反变换
    model = SingleTaskGP(
        train_X=train_x,
        train_Y=train_y,
        input_transform=input_transform,
        outcome_transform=outcome_transform,
    )

    # 4. 训练模型 (拟合超参数 Lengthscale, Outputscale 等)
    # 使用 Exact Marginal Log Likelihood 作为损失函数
    mll = ExactMarginalLogLikelihood(model.likelihood, model)

    # BoTorch 提供的自动拟合工具，会自动调用优化器
    # 这里的 fit_gpytorch_mll 可能会报警告，通常忽略即可
    fit_gpytorch_mll(mll)

    return model