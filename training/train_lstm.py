import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class LSTMDataset(Dataset):
    def __init__(self, data, lookback):
        self.X = []
        self.y = []
        for i in range(lookback, len(data)):
            self.X.append(data[i - lookback:i])
            self.y.append(data[i])
        self.X = torch.tensor(np.asarray(self.X), dtype=torch.float32).unsqueeze(-1)
        self.y = torch.tensor(np.asarray(self.y), dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train_lstm(model, dataset, epochs=20, lr=1e-3, batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()

    for epoch in range(epochs):
        total_loss = 0.0

        for X, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss={total_loss/len(loader):.6f}")
