"""五个冻结 baseline 的本地 PyTorch 实现，权重一律随机初始化。"""
from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class UNet(nn.Module):
    """五层经典 U-Net，通道宽度 32/64/128/256/512。"""
    output_channels = 1

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        widths = [base_channels * (2**i) for i in range(5)]
        self.encoders = nn.ModuleList()
        previous = in_channels
        for width in widths[:-1]:
            self.encoders.append(ConvBlock(previous, width))
            previous = width
        self.bottleneck = ConvBlock(widths[-2], widths[-1])
        self.up_projections = nn.ModuleList()
        self.decoders = nn.ModuleList()
        current = widths[-1]
        for width in reversed(widths[:-1]):
            self.up_projections.append(nn.Conv2d(current, width, 1, bias=False))
            self.decoders.append(ConvBlock(width * 2, width))
            current = width
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(widths[0], out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        original_size = x.shape[-2:]
        skips: list[Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for skip, projection, decoder in zip(reversed(skips), self.up_projections, self.decoders):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = projection(x)
            x = decoder(torch.cat([skip, x], dim=1))
        x = self.head(x)
        return F.interpolate(x, size=original_size, mode="bilinear", align_corners=False)


class AttentionGate(nn.Module):
    def __init__(self, skip_channels: int, gate_channels: int, inter_channels: int) -> None:
        super().__init__()
        self.skip_projection = nn.Sequential(nn.Conv2d(skip_channels, inter_channels, 1, bias=False), nn.BatchNorm2d(inter_channels))
        self.gate_projection = nn.Sequential(nn.Conv2d(gate_channels, inter_channels, 1, bias=False), nn.BatchNorm2d(inter_channels))
        self.attention = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(inter_channels, 1, 1), nn.Sigmoid())

    def forward(self, skip: Tensor, gate: Tensor) -> Tensor:
        return skip * self.attention(self.skip_projection(skip) + self.gate_projection(gate))


class AttentionUNet(UNet):
    """在 U-Net 四个 skip connection 上使用 attention gate。"""
    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__(in_channels, out_channels, base_channels)
        widths = [base_channels * (2**i) for i in range(5)]
        self.attention_gates = nn.ModuleList(
            AttentionGate(width, width, max(width // 2, 1)) for width in reversed(widths[:-1])
        )

    def forward(self, x: Tensor) -> Tensor:
        original_size = x.shape[-2:]
        skips: list[Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for skip, gate, projection, decoder in zip(
            reversed(skips), self.attention_gates, self.up_projections, self.decoders
        ):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = projection(x)
            attended = gate(skip, x)
            x = decoder(torch.cat([attended, x], dim=1))
        x = self.head(x)
        return F.interpolate(x, size=original_size, mode="bilinear", align_corners=False)


class ResNetBottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels: int, planes: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        out_channels = planes * self.expansion
        self.conv1 = nn.Conv2d(in_channels, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(identity)
        return self.relu(out + identity)


def _resnet_layer(in_channels: int, planes: int, blocks: int, stride: int, dilation: int) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = [ResNetBottleneck(in_channels, planes, stride, dilation)]
    out_channels = planes * ResNetBottleneck.expansion
    layers.extend(ResNetBottleneck(out_channels, planes, 1, dilation) for _ in range(blocks - 1))
    return nn.Sequential(*layers), out_channels


class ASPP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 256, rates: tuple[int, ...] = (6, 12, 18)) -> None:
        super().__init__()
        branches: list[nn.Module] = [
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        ]
        branches.extend(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for rate in rates
        )
        self.branches = nn.ModuleList(branches)
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            # physical batch=1 时，global pooled branch 的 BatchNorm 不可训练；GroupNorm 可稳定处理 1×1。
            nn.GroupNorm(32, out_channels),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(branches) + 1), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x: Tensor) -> Tensor:
        pooled = self.image_pool(x)
        pooled = F.interpolate(pooled, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([*(branch(x) for branch in self.branches), pooled], dim=1))


class DeepLabV3Plus(nn.Module):
    """ResNet-50 OS=16、ASPP 与低层特征 decoder 的 DeepLabV3+。"""
    output_channels = 1

    def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1, c1 = _resnet_layer(64, 64, 3, 1, 1)
        self.layer2, c2 = _resnet_layer(c1, 128, 4, 2, 1)
        self.layer3, c3 = _resnet_layer(c2, 256, 6, 2, 1)
        self.layer4, c4 = _resnet_layer(c3, 512, 3, 1, 2)
        self.aspp = ASPP(c4, 256)
        self.low_projection = nn.Sequential(nn.Conv2d(c1, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(
            nn.Conv2d(304, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, out_channels, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        original_size = x.shape[-2:]
        x = self.stem(x)
        low = self.layer1(x)
        x = self.layer2(low)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.aspp(x)
        x = F.interpolate(x, size=low.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder(torch.cat([x, self.low_projection(low)], dim=1))
        return F.interpolate(x, size=original_size, mode="bilinear", align_corners=False)


class SegNetBlock(nn.Module):
    def __init__(self, channels: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for in_channels, out_channels in zip(channels, channels[1:]):
            layers.extend([nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)])
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class SegNet(nn.Module):
    """VGG16-width encoder、pooling indices 与 max-unpool decoder。"""
    output_channels = 1

    def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
        super().__init__()
        self.encoders = nn.ModuleList([
            SegNetBlock([in_channels, 64, 64]),
            SegNetBlock([64, 128, 128]),
            SegNetBlock([128, 256, 256, 256]),
            SegNetBlock([256, 512, 512, 512]),
            SegNetBlock([512, 512, 512, 512]),
        ])
        self.decoders = nn.ModuleList([
            SegNetBlock([512, 512, 512, 512]),
            SegNetBlock([512, 512, 512, 256]),
            SegNetBlock([256, 256, 256, 128]),
            SegNetBlock([128, 128, 64]),
            SegNetBlock([64, 64, 64]),
        ])
        self.pool = nn.MaxPool2d(2, stride=2, return_indices=True)
        self.unpool = nn.MaxUnpool2d(2, stride=2)
        self.head = nn.Conv2d(64, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        original_size = x.shape[-2:]
        indices: list[Tensor] = []
        sizes: list[torch.Size] = []
        for encoder in self.encoders:
            x = encoder(x)
            sizes.append(x.size())
            x, index = self.pool(x)
            indices.append(index)
        for decoder, index, size in zip(self.decoders, reversed(indices), reversed(sizes)):
            x = self.unpool(x, index, output_size=size)
            x = decoder(x)
        x = self.head(x)
        return F.interpolate(x, size=original_size, mode="bilinear", align_corners=False)


class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.probability == 0.0:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x * random_tensor.floor() / keep


class OverlapPatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int, stride: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=kernel // 2)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x: Tensor) -> tuple[Tensor, int, int]:
        x = self.projection(x)
        height, width = x.shape[-2:]
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).reshape(x.shape[0], -1, height, width), height, width


class EfficientSelfAttention(nn.Module):
    def __init__(self, dimension: int, heads: int, reduction: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dimension = dimension // heads
        self.scale = self.head_dimension**-0.5
        self.query = nn.Linear(dimension, dimension)
        self.key_value = nn.Linear(dimension, dimension * 2)
        self.reduction = reduction
        self.spatial_reduction = nn.Conv2d(dimension, dimension, reduction, stride=reduction) if reduction > 1 else nn.Identity()
        self.reduction_norm = nn.LayerNorm(dimension) if reduction > 1 else nn.Identity()
        self.projection = nn.Linear(dimension, dimension)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, count, dimension = x.shape
        q = self.query(x).reshape(batch, count, self.heads, self.head_dimension).permute(0, 2, 1, 3)
        reduced = x.transpose(1, 2).reshape(batch, dimension, height, width)
        reduced = self.spatial_reduction(reduced).flatten(2).transpose(1, 2)
        reduced = self.reduction_norm(reduced)
        kv = self.key_value(reduced).reshape(batch, -1, 2, self.heads, self.head_dimension).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        attention = (q * self.scale) @ k.transpose(-2, -1)
        attention = attention.softmax(dim=-1)
        out = (attention @ v).transpose(1, 2).reshape(batch, count, dimension)
        return self.projection(out)


class MixFeedForward(nn.Module):
    def __init__(self, dimension: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = dimension * expansion
        self.fc1 = nn.Linear(dimension, hidden)
        self.depthwise = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden, dimension)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, _, _ = x.shape
        x = self.fc1(x).transpose(1, 2).reshape(batch, -1, height, width)
        x = self.depthwise(x).flatten(2).transpose(1, 2)
        return self.fc2(self.activation(x))


class MiTBlock(nn.Module):
    def __init__(self, dimension: int, heads: int, reduction: int, drop_path: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dimension)
        self.attention = EfficientSelfAttention(dimension, heads, reduction)
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dimension)
        self.mlp = MixFeedForward(dimension)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        x = x + self.drop_path1(self.attention(self.norm1(x), height, width))
        return x + self.drop_path2(self.mlp(self.norm2(x), height, width))


class MiTStage(nn.Module):
    def __init__(self, in_channels: int, dimension: int, kernel: int, stride: int, depth: int, heads: int, reduction: int, drop_paths: list[float]) -> None:
        super().__init__()
        self.embedding = OverlapPatchEmbedding(in_channels, dimension, kernel, stride)
        self.blocks = nn.ModuleList(MiTBlock(dimension, heads, reduction, rate) for rate in drop_paths)
        self.norm = nn.LayerNorm(dimension)

    def forward(self, x: Tensor) -> Tensor:
        x, height, width = self.embedding(x)
        for block in self.blocks:
            x = block(x.flatten(2).transpose(1, 2), height, width)
            x = x.transpose(1, 2).reshape(x.shape[0], -1, height, width)
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).reshape(x.shape[0], -1, height, width)


class SegFormerMiTB0(nn.Module):
    """MiT-B0（dims 32/64/160/256，depth 2/2/2/2）+ SegFormer decode head。"""
    output_channels = 1

    def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
        super().__init__()
        dimensions = [32, 64, 160, 256]
        depths = [2, 2, 2, 2]
        heads = [1, 2, 5, 8]
        reductions = [8, 4, 2, 1]
        rates = torch.linspace(0.0, 0.1, sum(depths)).tolist()
        stages: list[nn.Module] = []
        in_dim = in_channels
        index = 0
        for stage_index, dim in enumerate(dimensions):
            kernel, stride = (7, 4) if stage_index == 0 else (3, 2)
            stage_rates = rates[index : index + depths[stage_index]]
            stages.append(MiTStage(in_dim, dim, kernel, stride, depths[stage_index], heads[stage_index], reductions[stage_index], stage_rates))
            in_dim = dim
            index += depths[stage_index]
        self.stages = nn.ModuleList(stages)
        self.projections = nn.ModuleList(nn.Conv2d(dim, 256, 1) for dim in dimensions)
        self.fuse = nn.Sequential(nn.Conv2d(256 * 4, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.dropout = nn.Dropout2d(0.1)
        self.head = nn.Conv2d(256, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        original_size = x.shape[-2:]
        features: list[Tensor] = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        output_size = features[0].shape[-2:]
        projected = [self.projections[0](features[0])]
        projected.extend(
            F.interpolate(projection(feature), size=output_size, mode="bilinear", align_corners=False)
            for projection, feature in zip(self.projections[1:], features[1:])
        )
        x = self.head(self.dropout(self.fuse(torch.cat(projected, dim=1))))
        return F.interpolate(x, size=original_size, mode="bilinear", align_corners=False)


MODEL_FACTORIES: dict[str, Callable[[], nn.Module]] = {
    "U-Net": UNet,
    "UNet": UNet,
    "Attention U-Net": AttentionUNet,
    "DeepLabV3+": DeepLabV3Plus,
    "SegNet": SegNet,
    "SegFormer MiT-B0": SegFormerMiTB0,
}


def initialize_from_scratch(model: nn.Module) -> None:
    """固定通用随机初始化；不读入任何外部权重。"""
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def build_model(name: str, seed: int | None = None) -> nn.Module:
    if name not in MODEL_FACTORIES:
        raise KeyError(f"未注册 baseline: {name}")
    if seed is not None:
        torch.manual_seed(seed)
    model = MODEL_FACTORIES[name]()
    initialize_from_scratch(model)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
