import torch

T=1000
beta_start=0.0001
beta_end=0.02

betas=torch.linspace(beta_start,beta_end,T)
alphas=1-betas
alpha_bars=torch.cumprod(alphas,dim=0)

print(alpha_bars[0])
print(alpha_bars[-1])

def add_noise(x0,t,alpha_bars):
    alpha_bars_t=alpha_bars[t]
    noise=torch.randn_like(x0)
    xt=torch.sqrt(alpha_bars_t)*x0+torch.sqrt(1-alpha_bars_t)*noise
    return xt,noise

import torchvision
import matplotlib.pyplot as plt

dataset=torchvision.datasets.MNIST(root="./data",train=True,download=True)
img,label=dataset[0]

x0=torchvision.transforms.functional.to_tensor(img)
x0=x0*2-1

fig, axes = plt.subplots(1, 4, figsize=(12, 3))

axes[0].imshow(x0.squeeze(), cmap='gray')
axes[0].set_title("original")

for i, t in enumerate([100, 500, 999]):
    xt, noise = add_noise(x0, t, alpha_bars)
    axes[i+1].imshow(xt.squeeze(), cmap='gray')
    axes[i+1].set_title(f"t={t}")

plt.show()