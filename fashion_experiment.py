# %%
import torch
import numpy as np
from model import UNet
from noise_schedule import T, add_noise,alpha_bars
from train_fashion import train_loader, device


def train_once(channels, num_epochs=60):
    model = UNet(channels=channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for epoch in range(num_epochs):
        epoch_losses = []
        for x0_batch, _ in train_loader:
            x0_batch = x0_batch.to(device)
            x0_batch = x0_batch * 2 - 1
            batch_size = x0_batch.shape[0]
            t = torch.randint(0, T, (batch_size,), device=device)

            xt, noise = add_noise(x0_batch, t, alpha_bars)
            predicted_noise = model(xt, t)
            loss = torch.nn.functional.mse_loss(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f"  epoch {epoch}: {avg_loss:.4f}")

    return avg_loss

alpha_bars=alpha_bars.to(device)
# %%
results = {}

for channels in [(32, 64, 128), (64, 128, 256)]:
    losses = []
    for run in range(3):
        final_loss = train_once(channels, num_epochs=60)
        losses.append(final_loss)
        print(f"channels={channels}, run={run}: final avg_loss={final_loss:.4f}")

    results[channels] = (np.mean(losses), np.std(losses))

for channels, (mean_loss, std_loss) in results.items():
    se = std_loss / np.sqrt(3)
    print(f"channels={channels}: mean={mean_loss:.4f}, std={std_loss:.4f}, SE={se:.4f}")

# %%
from train_fashion import train_loader
import matplotlib.pyplot as plt

x0_batch, labels = next(iter(train_loader))
print(labels[:5])

img = x0_batch[0, 0]
plt.imshow(img, cmap='gray')
plt.show()
# %%
