"""编码器映射独立前向参照检查。只使用 CPU 和固定合成输入，不读取医学数据。"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torchvision
import mapping as mp

HERE = Path(__file__).resolve().parent
for parent in HERE.parents:
    directory = parent / "D0_experiment_freeze" / "src"
    if (directory / "models.py").is_file():
        sys.path.insert(0, str(directory))
        break
import models

LABELS = {mp.RESNET: "DeepLabV3+", mp.MIT: "SegFormer MiT-B0"}
EXPECTED_CODE = "58d69d94df9d3b255e460c38aef8862346dcee6ac32122ccd04bf55bff8903f8"


def fingerprint(tensors):
    digest = sha256()
    for name, tensor in sorted(tensors.items()):
        digest.update(name.encode())
        digest.update(str((tensor.shape, tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_features(local, reference, architecture, x):
    stages = {}

    def compare(name, actual, expected):
        tol = 0 if architecture == mp.RESNET else 5e-5
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        stages[name] = {"shape": list(actual.shape),
                        "max_abs_error": (actual - expected).abs().max().item(),
                        "rtol": tol, "atol": tol}

    if architecture == mp.RESNET:
        z = local.stem(x)
        y = reference.maxpool(reference.relu(reference.bn1(reference.conv1(x))))
        compare("stem", z, y)
        for i in range(1, 4):
            z = getattr(local, f"layer{i}")(z)
            y = getattr(reference, f"layer{i}")(y)
            compare(f"layer{i}", z, y)
        native = reference.layer4(y)
        z = local.layer4(z)
        stages["layer4_native"] = {"reference": list(native.shape), "local": list(z.shape),
                                   "comparison": "NOT_COMPARABLE_OS32_VS_OS16"}
        # 参照模型显式模拟本地最后阶段每一个 3×3 卷积，首块也取膨胀率 2。
        reference.layer4[0].downsample[0].stride = (1, 1)
        reference.layer4[0].stride = 1
        for block in reference.layer4:
            block.conv2.stride = (1, 1)
            block.conv2.padding = (2, 2)
            block.conv2.dilation = (2, 2)
        compare("layer4_os16", z, reference.layer4(y))
    else:
        outputs = reference(pixel_values=x, output_hidden_states=True).hidden_states
        for index, (stage, expected) in enumerate(zip(local.stages, outputs, strict=True), 1):
            x = stage(x)
            compare(f"stage{index}", x, expected)
    return stages


def create_reference(arch, path):
    torch.manual_seed(1841)
    if arch == mp.RESNET:
        ref = torchvision.models.resnet50(weights=None)
        head = "fc."
    else:
        from transformers import SegformerConfig, SegformerForImageClassification
        config = SegformerConfig(num_labels=1000, hidden_sizes=[32, 64, 160, 256],
                                 num_attention_heads=[1, 2, 5, 8], depths=[2, 2, 2, 2],
                                 patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
                                 sr_ratios=[8, 4, 2, 1], mlp_ratios=[4] * 4,
                                 drop_path_rate=0.1, layer_norm_eps=1e-6)
        ref = SegformerForImageClassification(config)
        head = "classifier."
        assert all(m.eps == 1e-5 for m in ref.modules() if isinstance(m, torch.nn.LayerNorm))
    source = mp.checked_source(arch, path) if path else ref.state_dict()
    # 参照模型也不从权重读取分类层；保留占位层无从外部加载的参数。
    state = {k: v for k, v in source.items() if not k.startswith(head)}
    state.update({k: v for k, v in ref.state_dict().items() if k.startswith(head)})
    ref.load_state_dict(state, strict=True)
    return ref.eval(), source


def reject_invalid(local, arch, source):
    blocked = []
    first = "conv1.weight" if arch == mp.RESNET else "segformer.encoder.block.0.0.attention.self.key.weight"
    missing = source.copy()
    del missing[first]
    invalid = source[first].clone()
    invalid.flatten()[0] = float("nan")
    before = fingerprint(local.state_dict())
    for label, payload in [
        ("missing", missing), ("extra", {**source, "alien.weight": source[first]}),
        ("shape", {**source, first: source[first][:-1]}),
        ("dtype", {**source, first: source[first].to(torch.float16)}),
        ("nonfinite", {**source, first: invalid}),
    ]:
        try:
            mp._convert(local, arch, payload)
        except ValueError:
            blocked.append(label)
        else:
            raise AssertionError(label)
    assert fingerprint(local.state_dict()) == before
    return blocked


@torch.no_grad()
def audit(arch, path):
    reference, source = create_reference(arch, path)
    local = models.build_model(LABELS[arch], 101).eval()
    enc, plan = mp.encoder_plan(local, arch)
    downstream = {k: v for k, v in local.state_dict().items() if k not in plan}
    head_before = fingerprint(downstream)
    encoder_before = fingerprint(enc.state_dict())
    rng = torch.random.get_rng_state().clone()
    summary = mp.load_encoder(local, arch, path) if path else mp._convert(local, arch, source)
    assert torch.equal(torch.random.get_rng_state(), rng)
    head_after = fingerprint({k: v for k, v in local.state_dict().items() if k not in plan})
    encoder_after = fingerprint(enc.state_dict())
    assert head_after == head_before and encoder_before != encoder_after
    assert all(p.requires_grad for p in local.parameters())
    x = torch.randn((1, 3, 128, 160), generator=torch.Generator().manual_seed(20260927))
    features = check_features(local, reference, arch, x)
    summary.update({"status": "VERIFIED" if path else "SYNTHETIC_ONLY",
                    "head_before_sha256": head_before, "head_after_sha256": head_after,
                    "encoder_before_sha256": encoder_before, "encoder_after_sha256": encoder_after,
                    "rng_preserved": True, "all_trainable": True, "features": features,
                    "max_abs_feature_error": max(t.get("max_abs_error", 0) for t in features.values()),
                    "rejections": reject_invalid(local, arch, source) if not path else []})
    return summary, rows_for(arch, local, summary["status"], source)


def rows_for(arch, model, status, source=None):
    enc, plan = mp.encoder_plan(model, arch)
    param = set(dict(enc.named_parameters()))
    rows = []
    for name, tensor in enc.state_dict().items():
        keys = plan[name]
        rows.append(dict(architecture=arch, status=status, destination=name, source="|".join(keys),
                         category="parameter" if name in param else "buffer",
                         target_shape=json.dumps(list(tensor.shape)), numel=tensor.numel(),
                         dtype=str(tensor.dtype), source_shape=json.dumps(
                             [list(source[k].shape) for k in keys]) if source is not None else "",
                         operation="concat_K_then_V_dim0" if len(keys) == 2 else "copy",
                         exact_after_load="TRUE" if source is not None else "",
                         target_sha256=fingerprint({name: tensor}) if source is not None else ""))
    hd, _ = mp.HEAD[arch]
    for suffix in (".weight", ".bias"):
        key = hd + suffix
        rows.append(dict(architecture=arch, status=status, destination="", source=key,
                         category="classifier", source_shape=json.dumps(list(source[key].shape))
                         if source is not None else "", operation="exclude"))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resnet", type=Path)
    parser.add_argument("--mit", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resnet-only", action="store_true")
    args = parser.parse_args()
    if args.synthetic == bool(args.resnet or args.mit) or (args.resnet_only and args.mit):
        parser.error("Choose synthetic or real sources only, with compatible architecture flags")
    if not __debug__:
        raise RuntimeError("Run without -O")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    code = sha256(Path(models.__file__).read_bytes()).hexdigest()
    assert code == EXPECTED_CODE, "Unexpected baseline implementation"
    meta = {"architecture_audits": {}, "mode": "SYNTHETIC_ONLY" if args.synthetic else "REGISTERED_ONLY",
            "models_py_sha256": code, "mapping_sha256": sha256(Path(mp.__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "device": "cpu",
            "precision": "FP32", "fixed_input": {"seed": 20260927, "shape": [1, 3, 128, 160]}}
    rows = []
    for arch, path in [(mp.RESNET, args.resnet), (mp.MIT, args.mit)]:
        if arch == mp.MIT and args.resnet_only:
            continue
        if path or args.synthetic:
            if arch == mp.MIT:
                meta["transformers"] = importlib.metadata.version("transformers")
            report, records = audit(arch, path)
        else:
            model = models.build_model(LABELS[arch], 101)
            total, encoder = mp.MODEL_COUNTS[arch]
            report = {"architecture": arch, "status": "NOT_LOADED", "model_parameters": total,
                      "encoder_parameters": encoder, "loaded_parameters": 0,
                      "coverage": None, "missing": None, "unexpected": None,
                      "shape_mismatches": None, "tensor_exact": None, "features": None,
                      "reason": "No cleared source supplied. Static mapping only."}
            records = rows_for(arch, model, "NOT_LOADED")
        meta["architecture_audits"][arch] = report
        print(arch, report["status"], report.get("max_abs_feature_error"))
        rows.extend(records)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "ENCODER_COMPATIBILITY.json"
    if target.exists() and json.loads(target.read_text())["mode"] != meta["mode"]:
        raise RuntimeError("Separate output directories are mandatory")
    with (args.out / "WEIGHT_MAPPING_AUDIT.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    target.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
