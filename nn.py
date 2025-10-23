import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# =====================
# 1. Load .npz training data
# =====================
data = np.load("training_data.npz")
x_data = data["x"]      # shape: (N, 6)
f_data = data["f"]      # shape: (N, 6)

# Convert to torch tensors
x_tensor = torch.tensor(x_data, dtype=torch.float32)
f_tensor = torch.tensor(f_data, dtype=torch.float32)

# Dataset & loader
dataset = TensorDataset(x_tensor, f_tensor)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

# =====================
# 2. Define neural network approximator
# =====================
class DisturbanceEstimator(nn.Module):
    def __init__(self, in_dim=6, out_dim=6, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
    def forward(self, x):
        return self.net(x)

model = DisturbanceEstimator()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# =====================
# 3. Training loop
# =====================
epochs = 100
for epoch in range(epochs):
    total_loss = 0
    for x_batch, f_batch in loader:
        optimizer.zero_grad()
        f_pred = model(x_batch)
        loss = criterion(f_pred, f_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(loader)
    print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.6f}")

# =====================
# 4. Save the trained model
# =====================
torch.save(model.state_dict(), "disturbance_estimator.pth")
print("✅ Training complete. Model saved to disturbance_estimator.pth")
