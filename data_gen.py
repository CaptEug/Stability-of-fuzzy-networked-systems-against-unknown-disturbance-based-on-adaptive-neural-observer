import numpy as np
import torch

# Example data
x_data = torch.randn(1000, 6)      # 1000 samples of x(t) ∈ R^6
f_data = torch.randn(1000, 6)      # ground truth f(x) ∈ R^6

# Save to NPZ
np.savez('training_data.npz', x=x_data.numpy(), f=f_data.numpy())