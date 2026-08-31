import torch
import numpy as np
from noise_schedule import alpha_bars, add_noise
from model import UNet
from train import train_loader

model = UNet()
model.load_state_dict(torch.load("unet_mnist.pt", weights_only=True))
model.eval()

stds_by_t = {}

with torch.no_grad():
    for t_val in [0, 250, 500, 750, 999]:
        stds = []
        for _ in range(10):
            x0_batch = next(iter(train_loader))[0] * 2 - 1
            t_batch = torch.full((x0_batch.shape[0],), t_val, dtype=torch.long)
            xt, noise = add_noise(x0_batch, t_batch, alpha_bars)
            predicted_noise = model(xt, t_batch)
            stds.append(predicted_noise.std().item())
        stds_by_t[t_val] = (np.mean(stds), np.std(stds))

for t_val, (mean_std, se) in stds_by_t.items():
    print(f"t={t_val}: predicted_noise std 평균={mean_std:.4f}, 반복간 표준편차={se:.4f}")

with torch.no_grad():
    for t_val in [0, 250, 500, 750, 999]:
        x0_batch = next(iter(train_loader))[0] * 2 - 1
        t_batch = torch.full((x0_batch.shape[0],), t_val, dtype=torch.long)
        xt, noise = add_noise(x0_batch, t_batch, alpha_bars)
        print(f"t={t_val}: 진짜 noise std = {noise.std().item():.4f}")