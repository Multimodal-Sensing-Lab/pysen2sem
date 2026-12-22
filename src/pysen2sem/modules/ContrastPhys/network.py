"""The network of Contrast-Phys.

Architecture copied from Contrast-Phys (https://github.com/zhaodongsun/contrast-phys,
``PhysNetModel.py`` at commit ``eb33acf``, MIT License, (c) 2022 Zhaodong SUN; Sun and
Li, "Contrast-Phys: Unsupervised Video-based Remote Physiological Measurement via
Spatiotemporal Contrast", ECCV 2022). It is a 3D convolutional network, derived from
PhysNet, that turns a face video into a block of pulse signals, one for each cell of a
small spatial grid, and their mean. Layer and parameter names match the original code,
so that weights trained with it load without conversion.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(in_channels, pool):
    """Pooling followed by two 3 x 3 x 3 convolutions, each with batch norm and ELU."""
    return nn.Sequential(
        nn.AvgPool3d(kernel_size=pool, stride=pool, padding=0),
        nn.Conv3d(in_channels, 64, kernel_size=(3, 3, 3), stride=1, padding=(1, 1, 1)),
        nn.BatchNorm3d(64),
        nn.ELU(),
        nn.Conv3d(64, 64, kernel_size=(3, 3, 3), stride=1, padding=(1, 1, 1)),
        nn.BatchNorm3d(64),
        nn.ELU(),
    )


def _temporal():
    """One convolution along time, with batch norm and ELU."""
    return nn.Sequential(
        nn.Conv3d(64, 64, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0)),
        nn.BatchNorm3d(64),
        nn.ELU(),
    )


class ContrastPhysNet(nn.Module):
    """Face video to a spatiotemporal block of pulse signals.

    Args:
        spatial (int, optional): Side of the spatial grid of the output block. Defaults
            to ``2``, which gives four signals and their mean.
        in_channels (int, optional): Channels of the input video. Defaults to ``3``.
    """

    def __init__(self, spatial=2, in_channels=3):
        super().__init__()
        self.S = spatial
        self.start = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=(1, 5, 5), stride=1, padding=(0, 2, 2)),
            nn.BatchNorm3d(32),
            nn.ELU(),
        )
        self.loop1 = _block(32, (1, 2, 2))
        self.encoder1 = _block(64, (2, 2, 2))
        self.encoder2 = _block(64, (2, 2, 2))
        self.loop4 = _block(64, (1, 2, 2))
        self.decoder1 = _temporal()
        self.decoder2 = _temporal()
        self.end = nn.Sequential(
            nn.AdaptiveAvgPool3d((None, spatial, spatial)),
            nn.Conv3d(64, 1, kernel_size=(1, 1, 1), stride=1, padding=(0, 0, 0)),
        )

    def forward(self, x):
        """Run the network.

        Args:
            x (torch.Tensor): Video of shape ``(B, C, T, H, W)``. Each video is
                standardized by channel inside the network.

        Returns:
            torch.Tensor: Shape ``(B, S * S + 1, T)``: the signal of each cell of the
                grid, then their mean in the last row.
        """
        means = torch.mean(x, dim=(2, 3, 4), keepdim=True)
        stds = torch.std(x, dim=(2, 3, 4), keepdim=True)
        x = (x - means) / stds
        parity = []
        x = self.start(x)
        x = self.loop1(x)
        parity.append(x.size(2) % 2)
        x = self.encoder1(x)                                  # T / 2
        parity.append(x.size(2) % 2)
        x = self.encoder2(x)                                  # T / 4
        x = self.loop4(x)
        x = F.interpolate(x, scale_factor=(2, 1, 1))          # T / 2
        x = self.decoder1(x)
        x = F.pad(x, (0, 0, 0, 0, 0, parity[-1]), mode="replicate")
        x = F.interpolate(x, scale_factor=(2, 1, 1))          # T
        x = self.decoder2(x)
        x = F.pad(x, (0, 0, 0, 0, 0, parity[-2]), mode="replicate")
        x = self.end(x)                                       # (B, 1, T, S, S)
        signals = [x[:, :, :, a, b] for a in range(self.S) for b in range(self.S)]
        mean = sum(signals) / (self.S * self.S)
        return torch.cat(signals + [mean], 1)
