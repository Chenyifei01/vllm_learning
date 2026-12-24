import torch


def golden(x, w):
    return torch.relu(x.float() @ w.float())
