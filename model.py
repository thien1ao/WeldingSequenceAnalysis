import torch
from torch import nn
import torch.nn.functional as F


class ConvAE(nn.Module):
    def __init__(self, n_features, latent=8, hidden_channels=32, kernel_size=5, padding=None):
        super().__init__()
        self.n_features = n_features
        self.latent = latent
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        padding = kernel_size // 2 if padding is None else padding
        self.padding = padding
        self.config = {k: v for k, v in locals().items() if k not in ("self", "__class__")}

        self.enc1 = nn.Conv1d(n_features, hidden_channels, kernel_size, padding=padding)
        self.enc2 = nn.Conv1d(hidden_channels, latent, kernel_size, padding=padding)
        self.dec1 = nn.Conv1d(latent, hidden_channels, kernel_size, padding=padding)
        self.dec2 = nn.Conv1d(hidden_channels, n_features, kernel_size, padding=padding)

    def encode(self, x):
        x = F.max_pool1d(F.relu(self.enc1(x)), 2)
        return F.max_pool1d(F.relu(self.enc2(x)), 2)

    def decode(self, z, length=None):
        z = F.relu(self.dec1(F.interpolate(z, scale_factor=2)))
        z = F.interpolate(z, size=length) if length is not None else F.interpolate(z, scale_factor=2)
        return self.dec2(z)

    def forward(self, x):
        return self.decode(self.encode(x), length=x.shape[-1])

    def get_config(self):
        return self.config

    def save(self, path):
        torch.save({"model_state_dict": self.state_dict(), "config": self.get_config()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model = cls(**checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model

    @torch.no_grad()
    def MSE(self, x):
        self.eval()
        return ((x - self(x)) ** 2).mean((1, 2)).cpu().numpy()

    @torch.no_grad()
    def MSE_feature(self, x):
        self.eval()
        return ((self(x) - x)**2).mean(2).cpu().numpy()
