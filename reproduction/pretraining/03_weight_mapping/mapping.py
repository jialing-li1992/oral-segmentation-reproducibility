"""仅转换指定编码器。正式入口按完整文件摘要锁定，绝不从网络加载权重。"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

import torch
from torch import nn

RESNET = "DEEPLABV3PLUS"
MIT = "SEGFORMER"
ROOTS = {RESNET: ("stem", "layer1", "layer2", "layer3", "layer4"), MIT: ("stages",)}
MODEL_COUNTS = {RESNET: (40347041, 23508032), MIT: (3714401, 3319392)}
APPROVED = {RESNET: "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
            MIT: "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc"}
HEAD = {RESNET: ("fc", 2048), MIT: ("classifier", 256)}


def _require(ok, diagnostic):
    if not ok:
        raise ValueError(diagnostic)


def _conv(layer, kernel, stride=1, pad=0, dilation=1, groups=1, bias=False):
    actual = (layer.kernel_size, layer.stride, layer.padding, layer.dilation, layer.groups,
              layer.bias is not None, layer.padding_mode)
    expected = ((kernel, kernel), (stride, stride), (pad, pad), (dilation, dilation),
                groups, bias, "zeros")
    _require(actual == expected, f"Conv geometry {actual} != {expected}")


def _check_resnet(model):
    _conv(model.stem[0], 7, 2, 3)
    pool = model.stem[3]
    _require(isinstance(pool, nn.MaxPool2d) and (pool.kernel_size, pool.stride, pool.padding,
             pool.dilation, pool.ceil_mode) == (3, 2, 1, 1, False), "stem pool")
    _require(isinstance(model.stem[2], nn.ReLU), "stem activation")
    for s, (depth, stride, dilation, width) in enumerate(
            [(3, 1, 1, 64), (4, 2, 1, 128), (6, 2, 1, 256), (3, 1, 2, 512)], 1):
        stage = getattr(model, f"layer{s}")
        _require(len(stage) == depth, "depth")
        for b, block in enumerate(stage):
            _require(block.conv1.out_channels == width and block.conv3.out_channels == 4 * width,
                     "bottleneck")
            _conv(block.conv1, 1)
            _conv(block.conv2, 3, stride if b == 0 else 1, dilation, dilation)
            _conv(block.conv3, 1)
            if b == 0:
                _conv(block.downsample[0], 1, stride)
            else:
                _require(block.downsample is None, "residual shortcut")
    bn = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    _require(len(bn) == 61 and all(m.eps == 1e-5 and m.momentum == 0.1 and
             m.affine and m.track_running_stats for m in bn), "BatchNorm2d")
    for branch, rate in zip(model.aspp.branches[1:], [6, 12, 18], strict=True):
        _conv(branch[0], 3, 1, rate, rate)
    _require(model.low_projection[0].out_channels == 48 and
             isinstance(model.aspp.image_pool[2], nn.GroupNorm) and
             model.aspp.image_pool[2].num_groups == 32 and model.aspp.project[-1].p == 0.1,
             "DeepLabV3+ decoder")


def _check_mit(model):
    _require(len(model.stages) == 4, "stage count")
    for i, (d, heads, r) in enumerate([(32, 1, 8), (64, 2, 4), (160, 5, 2), (256, 8, 1)]):
        stage = model.stages[i]
        _conv(stage.embedding.projection, 3 if i else 7, 2 if i else 4, 1 if i else 3, bias=True)
        _require(len(stage.blocks) == 2 and stage.embedding.projection.out_channels == d, "embedding")
        for j, block in enumerate(stage.blocks):
            att = block.attention
            _require((att.heads, att.head_dimension, att.reduction) == (heads, d // heads, r)
                     and att.scale == (d // heads) ** -0.5 and att.key_value.out_features == 2*d,
                     "attention")
            if r > 1:
                _conv(att.spatial_reduction, r, r, bias=True)
                _require(isinstance(att.reduction_norm, nn.LayerNorm), "SR norm")
            else:
                _require(isinstance(att.spatial_reduction, nn.Identity) and
                         isinstance(att.reduction_norm, nn.Identity), "SR identity")
            _conv(block.mlp.depthwise, 3, 1, 1, groups=4*d, bias=True)
            _require(isinstance(block.mlp.activation, nn.GELU) and
                     block.mlp.fc1.out_features == 4*d, "Mix-FFN")
            for dp in (block.drop_path1, block.drop_path2):
                _require(abs(dp.probability - (2*i + j) * 0.1 / 7) < 1e-7, "DropPath")
        norms = [m for m in stage.modules() if isinstance(m, nn.LayerNorm)]
        _require(len(norms) == (8 if r > 1 else 6) and
                 all(m.eps == 1e-5 and m.normalized_shape == (d,) for m in norms), "LayerNorm")


def _hf_plan():
    """按 Transformers 4.49 SegformerForImageClassification 的前缀映射。"""
    plan = {}
    prefix = "segformer.encoder."

    def pair(target, *sources):
        for suffix in (".weight", ".bias"):
            plan[target + suffix] = tuple(prefix + src + suffix for src in sources)

    for i in range(4):
        stage = f"stages.{i}."
        emb = f"patch_embeddings.{i}."
        pair(stage + "embedding.projection", emb + "proj")
        pair(stage + "embedding.norm", emb + "layer_norm")
        pair(stage + "norm", f"layer_norm.{i}")
        for j in range(2):
            t = stage + f"blocks.{j}."
            s = f"block.{i}.{j}."
            pair(t + "norm1", s + "layer_norm_1")
            pair(t + "norm2", s + "layer_norm_2")
            pair(t + "attention.query", s + "attention.self.query")
            pair(t + "attention.key_value", s + "attention.self.key", s + "attention.self.value")
            pair(t + "attention.projection", s + "attention.output.dense")
            if i < 3:
                pair(t + "attention.spatial_reduction", s + "attention.self.sr")
                pair(t + "attention.reduction_norm", s + "attention.self.layer_norm")
            pair(t + "mlp.fc1", s + "mlp.dense1")
            pair(t + "mlp.depthwise", s + "mlp.dwconv.dwconv")
            pair(t + "mlp.fc2", s + "mlp.dense2")
    return plan


def encoder_plan(model, architecture):
    enc = nn.ModuleDict({name: getattr(model, name) for name in ROOTS[architecture]})
    counts = sum(p.numel() for p in model.parameters()), sum(p.numel() for p in enc.parameters())
    _require(counts == MODEL_COUNTS[architecture], f"model/encoder counts {counts}")
    if architecture == RESNET:
        _check_resnet(model)
        mapping = {name: (name.replace("stem.0.", "conv1.").replace("stem.1.", "bn1."),)
                   for name in enc.state_dict()}
    else:
        _check_mit(model)
        mapping = _hf_plan()
    _require(set(mapping) == set(enc.state_dict()), "target state keys")
    _require(max(Counter(k for group in mapping.values() for k in group).values()) == 1,
             "duplicated source key")
    return enc, mapping


def _convert(model, architecture, source):
    """合成测试也走同一转换路径。任何键、形状、类型或有限性校验失败均在装载前终止。"""
    enc, plan = encoder_plan(model, architecture)
    head, width = HEAD[architecture]
    removed = {head + ".weight": (1000, width), head + ".bias": (1000,)}
    required = set(removed) | {k for keys in plan.values() for k in keys}
    missing, extra = sorted(required - set(source)), sorted(set(source) - required)
    _require(not missing and not extra, f"missing={missing} extra={extra}")
    _require(all(source[k].shape == shape for k, shape in removed.items()), "classification head shape")
    converted, bad = {}, []
    for key, expected in enc.state_dict().items():
        parts = [source[s] for s in plan[key]]
        expected_part = expected.shape if len(parts) == 1 else (expected.shape[0] // 2, *expected.shape[1:])
        if not all(isinstance(t, torch.Tensor) and t.shape == expected_part and t.dtype == expected.dtype
                   and t.device.type == "cpu" and torch.isfinite(t).all().item() for t in parts):
            bad.append(key)
            continue
        converted[key] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    _require(not bad, f"shape/dtype/device/finite mismatch={bad}")
    _require(all(t.device.type == "cpu" for t in enc.state_dict().values()), "load before moving model to accelerator")
    enc.load_state_dict(converted, strict=True)
    after = enc.state_dict()
    for key, source_names in plan.items():
        for name, tensor in zip(source_names, after[key].chunk(len(source_names), dim=0)
                                if len(source_names) > 1 else (after[key],), strict=True):
            _require(torch.equal(source[name], tensor), f"loaded tensor differs: {name}")
    return {"architecture": architecture, "model_parameters": MODEL_COUNTS[architecture][0],
            "encoder_parameters": MODEL_COUNTS[architecture][1],
            "loaded_parameters": sum(p.numel() for p in enc.parameters()), "coverage": 1.0,
            "state_tensors": len(after), "parameter_tensors": len(list(enc.parameters())),
            "buffer_tensors": len(list(enc.buffers())), "source_tensors": len(source),
            "missing": [], "unexpected": [], "shape_mismatches": [], "excluded": sorted(removed),
            "tensor_exact": True, "max_abs_tensor_error": 0.0}


def checked_source(architecture, path):
    _require(architecture in APPROVED, "No approved checkpoint for this architecture")
    with Path(path).open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        _require(digest == APPROVED[architecture], f"unregistered sha256={digest}")
        file.seek(0)
        return torch.load(file, map_location="cpu", weights_only=True)


def load_encoder(model, architecture, path):
    """原位替换已随机初始化的 CPU 模型的编码器，不调用模型构造函数，不改变随机状态。"""
    stats = _convert(model, architecture, checked_source(architecture, path))
    stats["sha256"] = APPROVED[architecture]
    return stats
