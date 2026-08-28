from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CrossSensorAlign(nn.Module):
    def __init__(self, num_bands: int = 16, n_sensors: int = 3) -> None:
        super().__init__()
        self.stems = nn.ModuleList(
            [nn.Conv2d(num_bands, num_bands, kernel_size=1) for _ in range(n_sensors)]
        )

    def forward(self, x: torch.Tensor, sensor_ids: torch.Tensor) -> torch.Tensor:
        aligned = torch.stack([stem(x) for stem in self.stems], dim=0)
        batch_index = torch.arange(x.size(0), device=x.device)
        return aligned[sensor_ids, batch_index]


def flow_prior_4ch(x: torch.Tensor) -> torch.Tensor:
    band_mean = x.mean(dim=2)
    diff_1 = band_mean[:, 1] - band_mean[:, 0]
    diff_2 = band_mean[:, 2] - band_mean[:, 1]
    last = band_mean[:, -1]

    grad_x = torch.zeros_like(last)
    grad_y = torch.zeros_like(last)
    grad_x[:, :, 1:] = last[:, :, 1:] - last[:, :, :-1]
    grad_y[:, 1:, :] = last[:, 1:, :] - last[:, :-1, :]

    return torch.stack([diff_1, diff_2, grad_x, grad_y], dim=1)


class FlowWarp(nn.Module):
    def __init__(self, hidden_channels: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, hidden_channels, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 2, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, last_frame: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flow = self.net(prior[:, :2])
        flow = F.interpolate(flow, size=last_frame.shape[-2:], mode="bilinear", align_corners=False)
        flow = torch.tanh(flow) * 0.08

        batch_size, _, height, width = last_frame.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, height, device=last_frame.device),
            torch.linspace(-1, 1, width, device=last_frame.device),
            indexing="ij",
        )
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(batch_size, 1, 1, 1)
        grid = grid + flow.permute(0, 2, 3, 1)

        warped = F.grid_sample(last_frame, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return warped, flow


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class PrecipitationUNet(nn.Module):
    def __init__(
        self,
        seq_len: int = 3,
        base_ch: int = 32,
        img_size: int = 128,
        out_size: int = 41,
        num_bands: int = 16,
        n_sensors: int = 3,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.num_bands = num_bands
        self.out_size = out_size
        self.sensor_align = CrossSensorAlign(num_bands=num_bands, n_sensors=n_sensors)
        self.flow_warp = FlowWarp()

        in_channels = seq_len * num_bands + 4 + num_bands + 2
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.enc4 = ConvBlock(base_ch * 4, base_ch * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 16)
        self.up4 = UpBlock(base_ch * 16, base_ch * 8, base_ch * 8)
        self.up3 = UpBlock(base_ch * 8, base_ch * 4, base_ch * 4)
        self.up2 = UpBlock(base_ch * 4, base_ch * 2, base_ch * 2)
        self.up1 = UpBlock(base_ch * 2, base_ch, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

        self.register_buffer("sensor_id_scale", torch.tensor(float(max(n_sensors - 1, 1))))

    def forward(self, x: torch.Tensor, sensor_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_bands, height, width = x.shape
        if seq_len != self.seq_len or num_bands != self.num_bands:
            raise ValueError(f"Expected shape (B, {self.seq_len}, {self.num_bands}, H, W), got {tuple(x.shape)}")

        aligned_frames = []
        for t in range(seq_len):
            aligned_frames.append(self.sensor_align(x[:, t], sensor_ids))
        aligned = torch.stack(aligned_frames, dim=1)

        prior = flow_prior_4ch(aligned)
        last_frame = aligned[:, -1]
        warped_last, flow = self.flow_warp(last_frame, prior)
        features = torch.cat(
            [
                aligned.flatten(1, 2),
                prior,
                warped_last,
                flow,
            ],
            dim=1,
        )

        e1 = self.enc1(features)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        x = self.bottleneck(self.pool(e4))
        x = self.up4(x, e4)
        x = self.up3(x, e3)
        x = self.up2(x, e2)
        x = self.up1(x, e1)
        x = self.head(x)
        return F.interpolate(x, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)


if __name__ == "__main__":
    model = PrecipitationUNet()
    frames = torch.randn(2, 3, 16, 128, 128)
    sensor_ids = torch.tensor([0, 2])
    output = model(frames, sensor_ids)
    assert output.shape == (2, 1, 41, 41)
    print(f"params={sum(p.numel() for p in model.parameters()):,}")