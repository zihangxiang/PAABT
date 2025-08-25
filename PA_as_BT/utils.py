# import numpy as np
# import matplotlib.pyplot as plt
import torch

def binary_entropy(p):
    if not isinstance(p, torch.Tensor):
        p = torch.tensor(p)
    return - p * torch.log2(p) - (1 - p) * torch.log2(1 - p)


