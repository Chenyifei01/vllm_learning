import torch


def golden(x):
    top = torch.amax(x, dim=-1, keepdim=True)
    e = torch.exp(x - top)
    return e / e.sum(dim=-1, keepdim=True)
