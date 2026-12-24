import torch


def golden(q, k, v):
    scores = q.float() @ k.float().transpose(-2, -1)
    return torch.softmax(scores * 0.08838834764831845, dim=-1) @ v.float()
