"""冻结的图像、polygon 与 resize/pad 数据处理。"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw


TARGET_SIZE = 512


@dataclass(frozen=True)
class SpatialMeta:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    scale: float
    padding_left: int
    padding_right: int
    padding_top: int
    padding_bottom: int

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _finite_points(points: Sequence[Sequence[Any]]) -> list[tuple[float, float]]:
    clean: list[tuple[float, float]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            clean.append((x, y))
    return clean


def rasterize_polygons(width: int, height: int, polygons: Sequence[Sequence[Sequence[Any]]]) -> np.ndarray:
    """把 polygon 并集栅格化为 H×W 的 uint8 二值 mask。"""
    if width <= 0 or height <= 0:
        raise ValueError("画布宽高必须为正数")
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for raw_points in polygons:
        points = _finite_points(raw_points)
        if len(set(points)) < 3:
            continue
        draw.polygon(points, fill=1)
    return (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)


def _via_polygons(annotation: Mapping[str, Any], record_index: int) -> list[list[tuple[float, float]]]:
    records = annotation.get("_via_img_metadata", {})
    values = list(records.values()) if isinstance(records, dict) else records
    index = int(record_index) - 1
    if index < 0 or index >= len(values):
        raise IndexError(f"VIA record_index 越界: {record_index}")
    regions = values[index].get("regions", [])
    if isinstance(regions, dict):
        regions = list(regions.values())
    polygons: list[list[tuple[float, float]]] = []
    for region in regions if isinstance(regions, list) else []:
        shape = region.get("shape_attributes", {}) or {}
        if str(shape.get("name", "")).casefold() != "polygon":
            continue
        xs, ys = shape.get("all_points_x", []), shape.get("all_points_y", [])
        if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) != len(ys):
            continue
        polygons.append(_finite_points(list(zip(xs, ys))))
    return polygons


def _labelme_polygons(annotation: Mapping[str, Any]) -> list[list[tuple[float, float]]]:
    polygons: list[list[tuple[float, float]]] = []
    for shape in annotation.get("shapes", []) or []:
        if str(shape.get("shape_type", "")).casefold() != "polygon":
            continue
        polygons.append(_finite_points(shape.get("points", [])))
    return polygons


def read_reference_mask(row: Mapping[str, Any], width: int | None = None, height: int | None = None) -> np.ndarray:
    """按 canonical row 读取 VIA 或 LabelMe polygon，返回原图空间二值 mask。"""
    image_path = Path(str(row.get("image_path") or row.get("original_image_path") or ""))
    annotation_path = Path(str(row.get("annotation_path") or row.get("lesion_annotation_path") or ""))
    if not image_path.is_file() or not annotation_path.is_file():
        raise FileNotFoundError(f"图像或标注路径不存在: {image_path}, {annotation_path}")
    if width is None or height is None:
        with Image.open(image_path) as image:
            width, height = image.size
    document = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    dataset = str(row.get("dataset", ""))
    if dataset.casefold() == "smart-om" or "_via_img_metadata" in document:
        record_index = row.get("record_index")
        if record_index in (None, ""):
            match = re.search(r"#record=(\d+)$", str(row.get("record_id", "")))
            if not match:
                raise ValueError("SMART VIA 记录缺少 record_index")
            record_index = match.group(1)
        polygons = _via_polygons(document, int(record_index))
    else:
        polygons = _labelme_polygons(document)
    return rasterize_polygons(int(width), int(height), polygons)


def resize_and_pad(
    image: Image.Image | np.ndarray,
    mask: np.ndarray,
    target_size: int = TARGET_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, SpatialMeta]:
    """保持长宽比缩放，再居中补边；返回 RGB、mask、valid mask 和空间元数据。"""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("RGB")
    mask_array = (np.asarray(mask) > 0).astype(np.uint8)
    if mask_array.shape != (image.height, image.width):
        raise ValueError("原图和 mask 尺寸不一致")
    scale = min(target_size / image.width, target_size / image.height)
    new_width = max(1, min(target_size, int(round(image.width * scale))))
    new_height = max(1, min(target_size, int(round(image.height * scale))))
    left = (target_size - new_width) // 2
    right = target_size - new_width - left
    top = (target_size - new_height) // 2
    bottom = target_size - new_height - top

    resized_image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    resized_mask = Image.fromarray(mask_array * 255).resize((new_width, new_height), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    canvas.paste(resized_image, (left, top))
    mask_canvas = Image.new("L", (target_size, target_size), 0)
    mask_canvas.paste(resized_mask, (left, top))
    valid = np.zeros((target_size, target_size), dtype=np.uint8)
    valid[top : top + new_height, left : left + new_width] = 1
    meta = SpatialMeta(image.width, image.height, new_width, new_height, scale, left, right, top, bottom)
    return np.asarray(canvas, dtype=np.uint8), (np.asarray(mask_canvas) > 0).astype(np.uint8), valid, meta


def restore_mask_to_original(mask_512: np.ndarray, meta: SpatialMeta | Mapping[str, Any]) -> np.ndarray:
    """去除 padding，并用 nearest-neighbor 还原到原图宽高。"""
    if not isinstance(meta, SpatialMeta):
        meta = SpatialMeta(**{key: meta[key] for key in SpatialMeta.__dataclass_fields__})
    x0, y0 = meta.padding_left, meta.padding_top
    cropped = np.asarray(mask_512)[y0 : y0 + meta.resized_height, x0 : x0 + meta.resized_width]
    restored = Image.fromarray((cropped > 0).astype(np.uint8) * 255).resize(
        (meta.original_width, meta.original_height), Image.Resampling.NEAREST
    )
    return (np.asarray(restored) > 0).astype(np.uint8)


def load_original_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

