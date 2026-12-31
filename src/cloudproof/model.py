import segmentation_models_pytorch as smp
import torch
from torch import nn

SENSORS = {"radar": 2, "camera": 13}


class Standardise(nn.Module):
    def __init__(self, bands: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, bands, 1, 1))
        self.register_buffer("deviation", torch.ones(1, bands, 1, 1))

    def fit(self, mean: torch.Tensor, deviation: torch.Tensor) -> None:
        self.mean.copy_(mean.view_as(self.mean))
        self.deviation.copy_(deviation.view_as(self.deviation))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return (image - self.mean) / self.deviation


class StackedNet(nn.Module):
    def __init__(self, sensors: str, encoder: str, weights: str | None = "imagenet") -> None:
        super().__init__()
        self.sensors = tuple(SENSORS) if sensors == "both" else (sensors,)
        self.standardise = nn.ModuleDict({name: Standardise(SENSORS[name]) for name in SENSORS})
        bands = sum(SENSORS[name] for name in self.sensors)
        self.net = smp.Unet(encoder, encoder_weights=weights, in_channels=bands, classes=1)

    def forward(self, radar: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        images = {"radar": radar, "camera": camera}
        return self.net(torch.cat([self.standardise[name](images[name]) for name in self.sensors], dim=1))


class Gate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 4, 8)
        self.score = nn.Sequential(
            nn.Conv2d(2 * channels, hidden, 1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 3, padding=1),
        )

    def forward(self, radar: torch.Tensor, camera: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trust = torch.sigmoid(self.score(torch.cat([radar, camera], dim=1)))
        return trust * radar + (1 - trust) * camera, trust


class GatedNet(nn.Module):
    def __init__(self, encoder: str, weights: str | None = "imagenet") -> None:
        super().__init__()
        self.standardise = nn.ModuleDict({name: Standardise(SENSORS[name]) for name in SENSORS})
        self.net = smp.Unet(encoder, encoder_weights=weights, in_channels=SENSORS["camera"], classes=1)
        self.radar_encoder = smp.encoders.get_encoder(encoder, in_channels=SENSORS["radar"], depth=5, weights=weights)
        self.gates = nn.ModuleList(Gate(c) if c else nn.Identity() for c in self.net.encoder.out_channels[1:])

    def fuse(self, radar: torch.Tensor, camera: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        camera = self.standardise["camera"](camera)
        camera_features = self.net.encoder(camera)
        radar_features = self.radar_encoder(self.standardise["radar"](radar))
        fused, trust = [camera_features[0]], []
        for gate, from_radar, from_camera in zip(self.gates, radar_features[1:], camera_features[1:]):
            if from_camera.shape[1] == 0:
                fused.append(from_camera)
                continue
            blend, share = gate(from_radar, from_camera)
            fused.append(blend)
            trust.append(share)
        return self.net.segmentation_head(self.net.decoder(fused)), trust

    def forward(self, radar: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        return self.fuse(radar, camera)[0]

    def radar_trust(self, radar: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        maps = self.fuse(radar, camera)[1]
        size = radar.shape[-2:]
        resized = [nn.functional.interpolate(m, size=size, mode="bilinear", align_corners=False) for m in maps]
        return torch.stack(resized).mean(0)


def build_model(sensors: str, encoder: str, fusion: str = "stack", weights: str | None = "imagenet") -> nn.Module:
    if fusion == "gated":
        if sensors != "both":
            raise ValueError("Gated fusion needs both sensors")
        return GatedNet(encoder, weights)
    return StackedNet(sensors, encoder, weights)
