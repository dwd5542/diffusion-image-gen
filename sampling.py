import torch
from noise_schedule import T, betas, alphas, alpha_bars, alpha_bars_prev, tilde_betas
from model import UNet

@torch.no_grad()
def sample(model, num_images=1, stop_t=0, device="cpu"):
    x = torch.randn(num_images, 1, 28, 28, device=device)

    alphas_d = alphas.to(device)
    alpha_bars_d = alpha_bars.to(device)
    betas_d = betas.to(device)
    tilde_betas_d = tilde_betas.to(device)

    for t in reversed(range(stop_t, T)):
        t_batch = torch.full((num_images,), t, dtype=torch.long, device=device)
        predicted_noise = model(x, t_batch)

        alpha_t = alphas_d[t]
        alpha_bar_t = alpha_bars_d[t]
        beta_t = betas_d[t]

        mu = (1 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * predicted_noise)

        if t > 0:
            z = torch.randn_like(x)
            sigma_t = torch.sqrt(tilde_betas_d[t])
            x = mu + sigma_t * z
        else:
            x = mu

    return x

if __name__ == "__main__":
    model=UNet()
    f=torch.load("unet_mnist.pt",weights_only=True)
    model.load_state_dict(f)

    import matplotlib.pyplot as plt

    torch.manual_seed(0)
    x_full = sample(model, num_images=9, stop_t=0)

    torch.manual_seed(0)
    x_early_stop = sample(model, num_images=9, stop_t=100)

    x_list=[x_full,x_early_stop]

    for x in x_list:

        fig, axes = plt.subplots(3, 3, figsize=(6, 6))

        for i, ax in enumerate(axes.flat):
            img = x[i, 0].detach()
            img = (img + 1) / 2
            ax.imshow(img, cmap='gray')
            ax.axis('off')

        plt.tight_layout()
        plt.show()

