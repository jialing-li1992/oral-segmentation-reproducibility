from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'04_training'))
from common import *
aud=js(R/'03_weight_mapping/ENCODER_COMPATIBILITY.json')['architecture_audits']
rows=[]
for arch in MODEL:
    cnn=arch==RESNET
    path=W/WEIGHT[arch];available=arch in APPROVED and path.exists()
    if available:check(sha(path)==APPROVED[arch])
    rows.append(dict(architecture=arch,source='TorchVision' if cnn else 'NVIDIA on Hugging Face',model_identifier='ResNet50_Weights.IMAGENET1K_V2' if cnn else 'nvidia/mit-b0',source_url='https://download.pytorch.org/models/resnet50-11ad3fa6.pth' if cnn else 'https://huggingface.co/nvidia/mit-b0',revision='torchvision 0.29.0 / 11ad3fa6' if cnn else '80983a413c30d36a39c20203974ae7807835e2b4',retrieval_date=dt.datetime.fromtimestamp(path.stat().st_mtime).date().isoformat() if available else '',pretraining_dataset='ImageNet-1K',license='TorchVision BSD-3-Clause code. No separate blanket weight grant inferred. Local research only, no redistribution.' if cnn else 'NVIDIA SegFormer section 3.3 research or evaluation only, including derivatives',local_path=str(path.relative_to(R)) if available else '',file_size=path.stat().st_size if available else '',sha256=sha(path) if available else '',compatibility_status=aud[arch]['status'] if available else 'BLOCKED_LICENSE_SCOPE',coverage=aud[arch]['coverage'] if available else ''))
save(W/'PRETRAINED_WEIGHT_REGISTRY.csv',rows)
