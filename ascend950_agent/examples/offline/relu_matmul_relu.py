import torch


def golden(x, w):
    return torch.relu(torch.relu(x).float() @ w.float())
