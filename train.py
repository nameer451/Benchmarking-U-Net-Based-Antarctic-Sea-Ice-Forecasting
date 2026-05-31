import torch
import torch.nn as nn
import numpy as np

class AreaWeightedLoss(nn.Module):
    def __init__(self, aux_path, device):
        super().__init__()
        # Load auxiliary data for weights 
        aux = np.load(aux_path)
        # Weight loss by cos(latitude) [cite: 150]
        weights = np.cos(np.deg2rad(aux['lat_grid'])) * (1 - aux['land_mask'])
        self.register_buffer('w', torch.from_numpy(weights).float().to(device))
        self.w = self.w / self.w.mean()

    def forward(self, pred, target):
        # Ensure weights broadcast across [Batch, Lead-time, H, W]
        w_expanded = self.w.view(1, 1, 80, 80)
        return (w_expanded * (pred - target)**2).mean()

def get_batch_data(batch):
    """Helper to handle both list/tuple and dict from DataLoader."""
    if isinstance(batch, dict):
        return batch['inputs'], batch['targets']
    return batch[0], batch[1]

def train_epoch(model, loader, optimizer, criterion, device, channels):
    model.train()
    total_loss = 0
    for batch in loader:
        inputs, targets = get_batch_data(batch)
        x = inputs[:, channels, ...].to(device)
        y = targets.to(device)
        
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def validate_epoch(model, loader, criterion, device, channels):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            inputs, targets = get_batch_data(batch)
            x = inputs[:, channels, ...].to(device)
            y = targets.to(device)
            total_loss += criterion(model(x), y).item()
    return total_loss / len(loader)
