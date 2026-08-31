import torch
import torchvision
from torch.utils.data import DataLoader

from noise_schedule import T, alpha_bars, add_noise
from model import UNet

train_dataset = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True,
    transform=torchvision.transforms.ToTensor()
)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
alpha_bars=alpha_bars.to(device)

if __name__ == "__main__":

    model = UNet(channels=(64,128,256)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    num_epochs = 100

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
        print(f"epoch {epoch}: avg loss {avg_loss:.4f}")

    torch.save(model.state_dict(), "unet_fashion.pt")

