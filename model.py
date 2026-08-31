import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

    def forward(self, t):
        device = t.device
        half_dim = self.d_model // 2
        i = torch.arange(half_dim, device=device)
        freqs = 1.0 / (10000 ** (2 * i / self.d_model))
        angles = t[:, None].float() * freqs[None, :]

        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return embedding


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.activation=nn.ReLU()

    def forward(self, x, t_emb):
        h = self.conv(x)
        t = self.time_proj(t_emb)
        t = t[:, :, None, None]
        h = h + t
        h=self.activation(h)
        return h


class UNet(nn.Module):
    def __init__(self, time_dim=64, channels=(32, 64, 128)):
        super().__init__()
        self.time_embedding = TimeEmbedding(d_model=time_dim)

        c1, c2, c3 = channels

        self.down1 = ConvBlock(1, c1, time_dim)
        self.down2 = ConvBlock(c1, c2, time_dim)
        self.bottleneck = ConvBlock(c2, c3, time_dim)

        self.up1 = ConvBlock(c3 + c2, c2, time_dim)
        self.up2 = ConvBlock(c2 + c1, c1, time_dim)

        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)
        
    def forward(self, x, t):
        t_emb = self.time_embedding(t)

        skip1 = self.down1(x, t_emb)
        x = self.pool(skip1)

        skip2 = self.down2(x, t_emb)
        x = self.pool(skip2)

        x = self.bottleneck(x, t_emb)

        x = self.upsample(x)
        x = torch.cat([x, skip2], dim=1)
        x = self.up1(x, t_emb)

        x = self.upsample(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.up2(x, t_emb)

        return self.out_conv(x)


if __name__ == "__main__":
    # TimeEmbedding 검증
    t_emb = TimeEmbedding(d_model=64)
    t = torch.tensor([0, 500, 501, 999])
    emb = t_emb(t)
    print(emb.shape)
    print(emb[0])

    cos_sim_neighbor = nn.functional.cosine_similarity(emb[1], emb[2], dim=0)
    cos_sim_far = nn.functional.cosine_similarity(emb[1], emb[3], dim=0)
    print("neighbor (t=500 vs 501):", cos_sim_neighbor)
    print("far (t=500 vs 999):", cos_sim_far)

    # ConvBlock 검증
    x = torch.randn(2, 1, 28, 28)
    t = torch.tensor([100, 500])
    block = ConvBlock(in_channels=1, out_channels=32, time_dim=64)
    out = block(x, t_emb(t))
    print("ConvBlock out:", out.shape)

    # UNet 전체 검증
    model = UNet()
    out = model(x, t)
    print("UNet out:", out.shape)