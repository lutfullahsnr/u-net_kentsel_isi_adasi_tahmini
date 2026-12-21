"""Hafif U-Net: 4 seviyeli kodlayıcı-kod çözücü + atlama (skip) bağlantıları."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Sequential):
    """(3x3 Conv -> BatchNorm -> ReLU) x 2"""

    def __init__(self, cin: int, cout: int):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """
    Girdi : (B, 3, H, W)  [NDVI, NDBI, Albedo]   (H, W 16'nın katı)
    Çıktı : (B, 1, H, W)  normalize LST

    base=16, depth=4  ->  kanallar 16-32-64-128 | darboğaz 256   (~1.9 M parametre)
    128x128 girdi  ->  128 -> 64 -> 32 -> 16 -> 8 (darboğaz) -> ... -> 128
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 16, depth: int = 4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth)]
        self.encoders = nn.ModuleList()
        c = in_ch
        for ch in chs:
            self.encoders.append(ConvBlock(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(chs[-1], chs[-1] * 2)
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        c = chs[-1] * 2
        for ch in reversed(chs):
            self.ups.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.decoders.append(ConvBlock(ch * 2, ch))   # skip ile birleşim -> 2*ch
            c = ch
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
