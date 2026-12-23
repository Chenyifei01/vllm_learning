import torch


def golden(x, gamma, eps=1e-6):
    inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return x * inv_rms * gamma
