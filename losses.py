import torch
import torch.nn.functional as F


def contrast(z, tau, labels=None):
    """输入按 [整个视图1, 整个视图2] 排列，分别平均每个锚点的正对。"""
    n = len(z)
    if n < 4 or n % 2 or tau <= 0:
        raise ValueError("需要两组视图，每组至少两张，温度必须为正")
    if labels is None:
        labels = torch.arange(n // 2, device=z.device)
    if labels.shape != (n // 2,):
        raise ValueError("标签数应等于原始图像数")
    ids = labels.repeat(2)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    positive = (ids[:, None] == ids[None, :]) & ~eye
    z = F.normalize(z, dim=1)
    scores = (z @ z.T / tau).masked_fill(eye, -torch.inf)
    logp = scores.log_softmax(dim=1).masked_fill(~positive, 0.)
    return -(logp.sum(1) / positive.sum(1)).mean()


def ntxent_loss(z, tau=0.2):
    return contrast(z, tau)


def supcon_loss(z, y, tau=0.2):
    return contrast(z, tau, y)
