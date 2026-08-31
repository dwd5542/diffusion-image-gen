# %%
import torch
import numpy as np
from model import UNet
from noise_schedule import T, alpha_bars, add_noise
from train import train_loader
from sampling import sample

def train_once(channels, num_epochs=20):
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

    return avg_loss

def train_and_get_model(channels, num_epochs=20):
    model = UNet(channels=channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for epoch in range(num_epochs):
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

    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

alpha_bars=alpha_bars.to(device)

# %%

results = {}

for channels in [(32, 64, 128), (64, 128, 256)]:
    losses = []
    for run in range(3):
        final_loss = train_once(channels, num_epochs=20)
        losses.append(final_loss)
        print(f"channels={channels}, run={run}: final avg_loss={final_loss:.4f}")

    results[channels] = (np.mean(losses), np.std(losses))

for channels, (mean_loss, std_loss) in results.items():
    se = std_loss / np.sqrt(3)
    print(f"channels={channels}: mean={mean_loss:.4f}, std={std_loss:.4f}, SE={se:.4f}")

# %%

torch.manual_seed(0)
model_large = train_and_get_model(channels=(64, 128, 256))
torch.save(model_large.state_dict(), "unet_mnist_large.pt")

torch.manual_seed(0)
model_small = train_and_get_model(channels=(32, 64, 128))
torch.save(model_small.state_dict(), "unet_mnist_small.pt")


torch.manual_seed(1)
x_small = sample(model_small, num_images=9, device=device)

torch.manual_seed(1)
x_large = sample(model_large, num_images=9, device=device)

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 3, figsize=(6, 6))
for i, ax in enumerate(axes.flat):
    img = x_small[i, 0].detach().cpu()
    img = (img + 1) / 2
    ax.imshow(img, cmap='gray')
    ax.axis('off')
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(3, 3, figsize=(6, 6))
for i, ax in enumerate(axes.flat):
    img = x_large[i, 0].detach().cpu()
    img = (img + 1) / 2
    ax.imshow(img, cmap='gray')
    ax.axis('off')
plt.tight_layout()
plt.show()
# %%
model_50 = UNet(channels=(64, 128, 256)).to(device)
model_50.load_state_dict(torch.load("unet_mnist_large.pt", weights_only=True, map_location=device))

torch.manual_seed(2)
x_50 = sample(model_50, num_images=9, device=device)

fig, axes = plt.subplots(3, 3, figsize=(6, 6))
for i, ax in enumerate(axes.flat):
    img = x_50[i, 0].detach().cpu()
    img = (img + 1) / 2
    ax.imshow(img, cmap='gray')
    ax.axis('off')
plt.tight_layout()
plt.show()
# %%
model_50 = UNet(channels=(64, 128, 256)).to(device)
model_50.load_state_dict(torch.load("unet_fashion.pt", weights_only=True, map_location=device))

torch.manual_seed(2)
x_50 = sample(model_50, num_images=9, device=device)

fig, axes = plt.subplots(3, 3, figsize=(6, 6))
for i, ax in enumerate(axes.flat):
    img = x_50[i, 0].detach().cpu()
    img = (img + 1) / 2
    ax.imshow(img, cmap='gray')
    ax.axis('off')
plt.tight_layout()
plt.show()
# %%
