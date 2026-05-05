from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SiamFCNet(nn.Module):
    """Small SiamFC network with AlexNet-style embedding and depthwise correlation."""

    def __init__(self, out_channels: int = 64):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, out_channels, kernel_size=3),
        )
        self.adjust = nn.Parameter(torch.tensor(0.001, dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, exemplar: torch.Tensor, search: torch.Tensor) -> torch.Tensor:
        z = self.embedding(exemplar)
        x = self.embedding(search)
        response = depthwise_xcorr(x, z)
        return response * self.adjust + self.bias


def depthwise_xcorr(search: torch.Tensor, exemplar: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = search.shape
    kernel = exemplar.reshape(batch * channels, 1, exemplar.shape[-2], exemplar.shape[-1])
    search = search.reshape(1, batch * channels, height, width)
    response = F.conv2d(search, kernel, groups=batch * channels)
    response = response.reshape(batch, channels, response.shape[-2], response.shape[-1])
    return response.sum(dim=1, keepdim=True)


def make_response_label(size: int = 17, radius: int = 2, device: torch.device | str = "cpu") -> torch.Tensor:
    coords = torch.arange(size, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    center = size // 2
    dist = torch.sqrt((xx - center).float() ** 2 + (yy - center).float() ** 2)
    return (dist <= radius).float().unsqueeze(0)


def load_siamfc_checkpoint(path: str, map_location: str | torch.device = "cpu") -> SiamFCNet:
    checkpoint = torch.load(path, map_location=map_location)
    out_channels = int(checkpoint.get("out_channels", 64)) if isinstance(checkpoint, dict) else 64
    model = SiamFCNet(out_channels=out_channels)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint)
    return model
