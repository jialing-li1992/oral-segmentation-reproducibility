"""读取原始图像、标注和历史划分，输出队列及重复审计。"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "evidence"
A2 = ROOT / "A2_dataset_audit"
A3 = ROOT / "A3_data_canonicalization"
D0 = ROOT / "D0_experiment_freeze"
C5 = ROOT / "C5A_pretraining_gate"
D2 = ROOT / "D2_statistical_analysis"
SMART_ROOT = A2 / "extracted/smart_om/SMART-OM.zip/SMART-OM"
ORAL_ROOT = A2 / "extracted/oraltrid/OralTriD.zip/OralTriD"
SEEDS = (11, 23, 37)
SETS = ("train", "validation", "test")
SITE_NAMES = {
    "DT": "Dorsal tongue",
    "VT": "Ventral tongue",
    "LB": "Left buccal mucosa",
    "RB": "Right buccal mucosa",
    "UL": "Upper lip",
    "LL": "Lower lip",
    "UA": "Upper arch",
    "LA": "Lower arch",
}
INDICES = np.arange(32)
COSINE = np.cos(np.pi * (INDICES[:, None] + 0.5) * INDICES[None, :] / 32)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with (OUT / path).open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def path_here(path):
    source = Path(path.split("::", 1)[-1])
    if source.is_file():
        return source
    for dataset, kind in (("SMART-OM", "smart_om"), ("OralTriD", "oraltrid")):
        marker = dataset + ".zip"
        if marker in source.parts:
            tail = source.parts[source.parts.index(marker):]
            return A2 / "extracted" / kind / Path(*tail)
    return source


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        if row.get(key):
            groups[row[key]].append(row)
    return groups


def chash(image):
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{rgb.width}x{rgb.height}/RGB\0".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def bits(values):
    result = 0
    for value in values.flat:
        result = (result << 1) | int(value)
    return result


def inspect_image(path):
    try:
        file_hash = sha(path)
        with Image.open(path) as image:
            image.load()
            pixel_hash = chash(image)
            gray = image.convert("L").resize((32, 32))
            dct = COSINE.T @ np.asarray(gray, dtype=float) @ COSINE
            block = dct[:8, :8]
            tiny = np.asarray(gray.resize((9, 8)), dtype=float)
            return dict(sha=file_hash, px=pixel_hash, width=image.width, height=image.height,
                        ph=bits(block > np.median(block[1:, 1:])),
                        dh=bits(tiny[:, 1:] > tiny[:, :-1]))
    except (OSError, ValueError) as exc:
        return {"error": type(exc).__name__}


@lru_cache(maxsize=225)
def via(path):
    return list(read_json(path)["_via_img_metadata"].values())


def points(raw):
    return [(float(x), float(y)) for x, y in raw if math.isfinite(float(x)) and math.isfinite(float(y))]


def polygon_canvas(width, height, polygons):
    mask = Image.new("L", (width, height))
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        if len(set(polygon)) >= 3:
            draw.polygon(polygon, fill=1)
    return mask


def via_polygons(record):
    regions = record.get("regions", [])
    if isinstance(regions, dict):
        regions = list(regions.values())
    shapes = [region.get("shape_attributes", {}) for region in regions]
    polygons = []
    malformed = 0
    for shape in shapes:
        if shape.get("name") != "polygon":
            continue
        xs = shape.get("all_points_x", [])
        ys = shape.get("all_points_y", [])
        polygon = points(zip(xs, ys))
        if len(xs) != len(ys) or len(set(polygon)) < 3 or len(polygon) != len(xs):
            malformed += 1
        else:
            polygons.append(polygon)
    return polygons, malformed, sum(shape.get("name") == "polyline" for shape in shapes)


def labelme(path):
    doc = read_json(path)
    polygons = [points(shape["points"]) for shape in doc.get("shapes", [])
                if shape.get("shape_type") == "polygon"]
    return doc, polygons


def exceeds(polygon, width, height, tolerance=0):
    return any(not (-tolerance <= x <= width + tolerance and -tolerance <= y <= height + tolerance)
               for x, y in polygon)


def describe_area(canvas):
    return canvas.histogram()[1]


def q(values):
    return [round(float(x), 8) for x in np.quantile(values, (0, .25, .5, .75, 1))] if values else []


def diagnosis(row):
    return " | ".join(sorted({label.strip().casefold() for label in row.get("official_diagnosis", "").split("|")
                               if label.strip()})) or "UNKNOWN"


def site(image_path):
    suffix = re.search(r"(AOM-L|DT|VT|LB|RB|UL|LL|UA|LA)\d*$", Path(image_path).stem, re.I)
    name = suffix.group(1).upper() if suffix else "UNKNOWN"
    directories = str(image_path).lower()
    dir_codes = [code for code, label in SITE_NAMES.items() if label.lower() in directories]
    official = name if name in SITE_NAMES else "UNKNOWN"
    # 发布说明定义八种正式编码。罕见目录用原词保留，避免擅自归到其他部位。
    if "angle" in directories and name == "AOM-L":
        official = "OTHER_ANGLE_OF_MOUTH"
    return official, bool(dir_codes and official not in dir_codes)


def profile(rows, category, patient=None):
    result = {
        "records": len(rows),
        "paths": len({r["image"] for r in rows if r.get("image")}),
        "unique_sha": len(group(rows, "sha")),
        "unique_decoded_rgb": len(group(rows, "px")),
        "duplicate_sha_groups": sum(len(items) > 1 for items in group(rows, "sha").values()),
        "duplicate_rgb_groups": sum(len(items) > 1 for items in group(rows, "px").values()),
        "class_records": dict(Counter(r[category] for r in rows)),
        "class_unique_sha": {
            name: len(group([r for r in rows if r[category] == name], "sha")) for name in sorted({r[category] for r in rows})
        },
        "known_patients": len(group(rows, patient)) if patient else None,
        "records_with_known_patient": sum(bool(r.get(patient)) for r in rows) if patient else None,
        "width_min_q1_median_q3_max": q([r["width"] for r in rows if "width" in r]),
        "height_min_q1_median_q3_max": q([r["height"] for r in rows if "height" in r]),
        "area_min_q1_median_q3_max": q([r["area"] for r in rows if "area" in r]),
        "area_bins": dict(Counter(area_bin(r["area"]) for r in rows if "area" in r)),
        "empty_masks": sum(r.get("area") == 0 for r in rows),
    }
    if patient:
        result["excluded_missing_patient_ids"] = sum(not r.get(patient) for r in rows)
        result["site_records"] = dict(Counter(r["site"] for r in rows))
        result["diagnosis_record_mentions"] = dict(Counter(
            label for r in rows for label in diagnosis(r).split(" | ")))
        result["class_patients"] = {
            name: len(group([r for r in rows if r[category] == name], patient))
            for name in sorted({r[category] for r in rows})
        }
    return result


def area_bin(area):
    if area == 0:
        return "0"
    if area <= .02:
        return "(0,2%]"
    if area <= .05:
        return "(2%,5%]"
    if area <= .15:
        return "(5%,15%]"
    return ">15%"


def audit_smart(images):
    canonical = read_csv(D0 / "manifests/smart_om_lesion_canonical.csv")
    eligibility = read_csv(D0 / "manifests/smart_om_experiment_eligibility.csv")
    expected = read_csv(D0 / "manifests/C1_SMART_PATIENT_POOL.csv")
    links = {(r["lesion_json_path"], int(r["record_index"])) for r in canonical}
    originals = [p for p in SMART_ROOT.glob("*/01. Unannotated/**/*")
                 if p.is_file() and p.suffix.casefold() in {".jpg", ".jpeg", ".png"}]
    originals_by_name = defaultdict(list)
    for path in originals:
        originals_by_name[path.name.casefold()].append(path)
    doc_paths = sorted(SMART_ROOT.glob("*/04. Lesion annotation/**/*.json"))
    observed_links = {(str(p), index) for p in doc_paths for index in range(1, len(via(p)) + 1)}
    assert links == observed_links, "SMART-OM 原始 VIA 记录与清单不一致"
    joined = []
    issues = Counter()
    shape_tallies = Counter()
    for row_number, (row, elig) in enumerate(zip(canonical, eligibility, strict=True), 2):
        path = path_here(row["original_image_path"]) if row["original_image_path"] else None
        ann = path_here(row["lesion_json_path"])
        idx = int(row["record_index"])
        record = via(ann)[idx - 1]
        polygons, malformed, polylines = via_polygons(record)
        shape_tallies["polygons"] += len(polygons)
        shape_tallies["polylines"] += polylines
        shape_tallies["malformed_polygons"] += malformed
        assert row["lesion_json_path"] == elig["lesion_annotation_path"]
        assert elig["record_id"].endswith(f"#record={idx}")
        same_names = originals_by_name[Path(record["filename"]).name.casefold()]
        size_matches = [p for p in same_names if p.stat().st_size == int(record["size"])]
        same_category = [p for p in size_matches if p.relative_to(SMART_ROOT).parts[0] == row["top_level_category"]]
        selected = same_category or size_matches
        pair_confirmed = len(selected) == 1
        if pair_confirmed != row["pair_status"].startswith("PAIRED_"):
            issues["filename_size_pair_status_mismatch"] += 1
        info = images.get(path, {})
        readable = bool(info and "error" not in info)
        hash_ok = readable and info["sha"] == row["original_sha256"]
        if pair_confirmed and (not hash_ok or selected[0] != path):
            issues["paired_source_content_or_path_mismatch"] += 1
        pt = row["subject_id_normalized"]
        reasons = []
        analysis_site, site_directory_conflict = site(path or record["filename"])
        value = {**elig, **{k: info[k] for k in ("sha", "px", "width", "height") if k in info},
                 "image": str(path) if path else "", "annotation": str(ann), "subject": pt,
                 "idx": idx, "site": analysis_site, "category": row["top_level_category"],
                 "pair_confirmed": pair_confirmed, "row": row_number}
        if site_directory_conflict and pair_confirmed:
            issues["site_directory_code_conflict"] += 1
            if elig["STRUCTURALLY_ELIGIBLE"] == "YES":
                issues["eligible_site_directory_code_conflict"] += 1
        if not pair_confirmed:
            reasons.append("ORIGINAL_IMAGE_PAIR_NOT_CONFIRMED")
        if readable:
            width, height = info["width"], info["height"]
            severe = any(exceeds(p, width, height, 1) for p in polygons)
            closed = [p for p in polygons if not exceeds(p, width, height, 1)]
            valid_mask = describe_area(polygon_canvas(width, height, closed)) > 0
            raw_canvas = polygon_canvas(width, height, polygons)
            value["area"] = describe_area(raw_canvas) / (width * height)
            value["mask_hash"] = hashlib.sha256(raw_canvas.tobytes()).hexdigest()
        else:
            reasons.append("ORIGINAL_IMAGE_UNREADABLE")
            severe, closed, valid_mask = False, [], False
        if not closed or not valid_mask:
            reasons.append("NO_VALID_CLOSED_POLYGON")
        if severe or (malformed and readable):
            reasons.append("SEVERE_OR_UNRESOLVED_POLYGON_COORDINATE_ANOMALY")
        if not valid_mask:
            reasons.append("BINARY_MASK_NOT_CONVERTIBLE")
        if not pt:
            reasons.append("SUBJECT_ID_NOT_RELIABLE")
        if not hash_ok:
            reasons.append("ORIGINAL_IMAGE_IDENTITY_NOT_VERIFIED_BY_SHA256")
        historical = elig["exclusion_reason"].split("|") if elig["exclusion_reason"] else []
        if reasons != historical:
            issues["eligibility_reason_mismatch"] += 1
        value["audited_exclusion_reasons"] = reasons
        joined.append(value)
    included = [r for r in joined if not r["audited_exclusion_reasons"]]
    paired = [r for r in joined if r["pair_confirmed"]]
    assert set(group(included, "record_id")) == set(group(expected, "record_id")), "C1 资格重算与历史不一致"
    assert not issues.get("filename_size_pair_status_mismatch")
    assert not issues.get("paired_source_content_or_path_mismatch")
    exclusions = [{"canonical_csv_row": r["row"], "paired_image": r["pair_confirmed"],
                   "category": r["category"], "historical_reasons": r["exclusion_reason"],
                   "recomputed_reasons": "|".join(r["audited_exclusion_reasons"])}
                  for r in joined if r["audited_exclusion_reasons"]]
    write_csv("cohort_smart_exclusions.csv", exclusions)
    return joined, paired, included, {
        "release_unannotated_files": len(originals),
        "raw_via_files": len(doc_paths),
        "records": len(joined),
        "paired": profile(paired, "category", "subject"),
        "c1": profile(included, "category", "subject"),
        "raw": profile(joined, "category", "subject"),
        "historic_pair_status": dict(Counter(r["pair_status"] for r in joined)),
        "excluded_unpaired": len(joined) - len(paired),
        "paired_exclusions_reason_combinations": dict(Counter("|".join(r["audited_exclusion_reasons"])
                                                   for r in paired if r["audited_exclusion_reasons"])),
        "shape_counts": dict(shape_tallies),
        "hash_and_eligibility_issues": dict(issues),
    }


def audit_oral(images):
    canonical = read_csv(D0 / "manifests/oraltrid_canonical.csv")
    core_source = read_csv(D0 / "manifests/C2_ORALTRID_POOL.csv")
    image_files = {p for p in ORAL_ROOT.glob("*/Images/*") if p.suffix.lower() in {".jpg", ".png", ".jpeg"}}
    annotation_files = set(ORAL_ROOT.glob("*/Annotations/*.json"))
    assert {path_here(r["image_path"]) for r in canonical} == image_files
    assert {path_here(r["annotation_path"]) for r in canonical} == annotation_files
    historical_pairs = {r["image_path"]: r for r in read_csv(A3 / "evidence/oraltrid_pair_verification.csv")}
    result = []
    issues = Counter()
    for row_number, r in enumerate(canonical, 2):
        path, ann = path_here(r["image_path"]), path_here(r["annotation_path"])
        image = images[path]
        assert "error" not in image
        doc, polygons = labelme(ann)
        width, height = image["width"], image["height"]
        raw_canvas = polygon_canvas(width, height, polygons)
        area = describe_area(raw_canvas) / (width * height)
        mask_hash = hashlib.sha256(raw_canvas.tobytes()).hexdigest()
        counts = dict(Counter(shape.get("shape_type", "UNKNOWN") for shape in doc.get("shapes", [])))
        checked = historical_pairs[r["image_path"]]
        checks = {
            "same_stem": path.stem == ann.stem,
            "byte_identity": image["sha"] == r["sha256"],
            "annotation_dimensions_match": (doc["imageWidth"], doc["imageHeight"]) == (width, height),
            "external_imagePath_matches_filename": Path(doc.get("imagePath", "")).name == path.name,
        }
        if doc.get("imageData"):
            data = base64.b64decode(doc["imageData"], validate=False)
            try:
                with Image.open(io.BytesIO(data)) as embedded:
                    rgb_same = chash(embedded) == image["px"]
                    if embedded.size != (width, height):
                        issues["embedded_dimensions_mismatch"] += 1
                byte_same = hashlib.sha256(data).hexdigest() == image["sha"]
                if rgb_same != (checked["embedded_rgb_pixels_identical"].lower() == "true"):
                    issues["embedded_pixel_status_vs_a3_mismatch"] += 1
                if byte_same != (checked["embedded_bytes_identical"].lower() == "true"):
                    issues["embedded_byte_status_vs_a3_mismatch"] += 1
            except (OSError, ValueError):
                issues["embedded_decode_error"] += 1
                rgb_same = byte_same = False
        else:
            issues["annotation_missing_embedded_image"] += 1
            rgb_same = byte_same = False
        issues.update(k + "_failures" for k, ok in checks.items() if not ok)
        assert checks["byte_identity"] and checks["same_stem"] and checks["annotation_dimensions_match"]
        result.append({**r, **image, "image": str(path), "annotation": str(ann), "row": row_number,
                       "area": area, "mask_hash": mask_hash, "polygon_counts": counts, "embedded_rgb_match": rgb_same,
                       "embedded_byte_match": byte_same,
                       "outside_polygons": sum(exceeds(p, width, height) for p in polygons)})
    source_key = {path_here(r["image_path"]): r for r in core_source}
    core = [dict(r, **{"canonical_relative_path": source_key[Path(r["image"])]["canonical_relative_path"],
                      "annotation_relative_path": source_key[Path(r["image"])]["annotation_relative_path"]})
            for r in result if Path(r["image"]) in source_key]
    stats = {
        "raw": profile(result, "class_folder"),
        "core": profile(core, "class_folder"),
        "archive_image_files": len(image_files),
        "archive_annotation_files": len(annotation_files),
        "embedded_rgb_matches": sum(r["embedded_rgb_match"] for r in result),
        "embedded_byte_matches": sum(r["embedded_byte_match"] for r in result),
        "records_with_outside_polygon": sum(r["outside_polygons"] > 0 for r in result),
        "outside_polygons": sum(r["outside_polygons"] for r in result),
        "records_with_nonpolygon": sum(any(k != "polygon" for k in r["polygon_counts"]) for r in result),
        "pairing_issues": dict(issues),
    }
    return result, core, stats


def duplicate_masks(rows, is_smart):
    rows_by_image = group(rows, "sha")
    records = []
    for values in rows_by_image.values():
        for a, b in combinations(values, 2):
            if is_smart:
                pa = via_polygons(via(Path(a["annotation"]))[a["idx"] - 1])[0]
                pb = via_polygons(via(Path(b["annotation"]))[b["idx"] - 1])[0]
            else:
                pa, pb = labelme(Path(a["annotation"]))[1], labelme(Path(b["annotation"]))[1]
            left = np.asarray(polygon_canvas(a["width"], a["height"], pa), dtype=bool)
            right = np.asarray(polygon_canvas(b["width"], b["height"], pb), dtype=bool)
            area_a, area_b = int(left.sum()), int(right.sum())
            intersect, union = int((left & right).sum()), int((left | right).sum())
            records.append({"dataset": "SMART-OM" if is_smart else "OralTriD", "source_csv_row_a": a["row"],
                            "source_csv_row_b": b["row"], "cross_label": a.get("class_folder", a.get("category")) != b.get("class_folder", b.get("category")),
                            "same_verified_patient": (bool(a["subject"]) and a["subject"] == b["subject"]) if is_smart else "UNKNOWN",
                            "identical_binary_mask": bool(np.array_equal(left, right)),
                            "area_a": area_a, "area_b": area_b, "intersection": intersect, "union": union,
                            "dice": (2 * intersect / (area_a + area_b)) if area_a + area_b else None,
                            "iou": (intersect / union) if union else None})
    return records


def near_pairs(first, second, images, cross=False):
    image_a = sorted({Path(r["image"]) for r in first if r.get("px")})
    image_b = sorted({Path(r["image"]) for r in second if r.get("px")})
    candidates = {}
    pairs = product(image_a, image_b) if cross else combinations(image_a, 2)
    for a, b in pairs:
        x, y = images[a], images[b]
        if x["sha"] == y["sha"]:
            continue
        pd, dd = (x["ph"] ^ y["ph"]).bit_count(), (x["dh"] ^ y["dh"]).bit_count()
        if pd <= 6 or dd <= 8 or x["px"] == y["px"]:
            candidates[(a, b)] = (pd, dd, x["px"] == y["px"])
    return candidates


def compare_a2_near(images, paired, oral):
    supported = {"SMART-OM": {Path(r["image"]) for r in paired}, "OralTriD": {Path(r["image"]) for r in oral}}
    result = defaultdict(Counter)
    for row in read_csv(A2 / "tables/near_duplicate_candidates.csv"):
        dataset = row["dataset"]
        if dataset not in supported:
            continue
        result[dataset]["all_a2_candidate_pairs"] += 1
        a, b = path_here(row["path_a"]), path_here(row["path_b"])
        if a not in supported[dataset] or b not in supported[dataset]:
            continue
        result[dataset]["in_current_raw_audit_scope"] += 1
        x, y = images[a], images[b]
        equal = ((x["ph"] ^ y["ph"]).bit_count(), (x["dh"] ^ y["dh"]).bit_count()) == (int(row["phash_distance"]), int(row["dhash_distance"]))
        result[dataset]["distances_match"] += equal
    return result


def partition_stats(rows):
    by_split = {s: [r for r in rows if r["split"] == s] for s in SETS}
    keys = ("identity", "pixel", "subject")
    overlap = {}
    for key in keys:
        sets = {s: set(group(items, key)) for s, items in by_split.items()}
        overlap[key] = {f"{a}_{b}": len(sets[a] & sets[b]) for a, b in combinations(SETS, 2)}
    descriptions = {}
    for s, items in by_split.items():
        descriptions[s] = {
            "records": len(items), "unique_images": len(group(items, "identity")),
            "unique_pixels": len(group(items, "pixel")),
            "patients": len(group(items, "subject")) if any(r["subject"] for r in rows) else None,
            "duplicate_groups_internal": sum(len(v) > 1 for v in group(items, "identity").values()),
            "class_records": dict(Counter(r["category"] for r in items)),
            "diagnosis_records": dict(Counter(diagnosis(r) for r in items if r["subject"])),
            "site_records": dict(Counter(r["site"] for r in items if r["subject"])),
            "area_min_q1_median_q3_max": q([r["area"] for r in items]),
            "empty_masks": sum(r["area"] == 0 for r in items),
        }
    return {"subsets": descriptions, "overlap": overlap,
            "cross_split_exact_groups": sum(len({r["split"] for r in v}) > 1 for v in group(rows, "identity").values())}


def split_near(rows, pairs):
    image_to_splits = defaultdict(set)
    for row in rows:
        image_to_splits[Path(row["image"])].add(row["split"])
    counts = Counter()
    for (a, b), _ in pairs.items():
        for left, right in combinations(SETS, 2):
            if ((left in image_to_splits[a] and right in image_to_splits[b]) or
                (right in image_to_splits[a] and left in image_to_splits[b])):
                counts[f"{left}_{right}"] += 1
    return dict(counts)


def partition_rows(fname, smart_index, oral_index):
    rows = []
    for r in read_csv(D0 / "frozen_splits" / fname):
        if "record_id" in r:
            source = smart_index[r["record_id"]]
            identity = r.get("image_identity_sha256") or r["original_sha256"]
            subject = r.get("subject_id") or r.get("subject_id_normalized")
            assert identity == source["sha"] and subject == source["subject"]
            if "image_path" in r:
                assert str(path_here(r["image_path"])) == source["image"]
        else:
            source = oral_index[str(path_here(r["image_path"]))]
            identity = r["image_identity_sha256"]
            subject = ""
            assert identity == source["sha"]
        rows.append({**source, **r, "subject": subject, "identity": identity, "pixel": source["px"],
                     "category": source.get("category") or source["class_folder"]})
    return rows


def smart_contrast(a, b):
    overlap = {}
    for s in SETS:
        left, right = [r for r in a if r["split"] == s], [r for r in b if r["split"] == s]
        overlap[s] = {
            "shared_patients": len(set(group(left, "subject")) & set(group(right, "subject"))),
            "shared_images": len(set(group(left, "identity")) & set(group(right, "identity"))),
            "shared_records": len(set(group(left, "record_id")) & set(group(right, "record_id"))),
            "same_complete_record_set": set(group(left, "record_id")) == set(group(right, "record_id")),
        }
    return overlap


def audit_split_integrity(included, core, near_smart, near_oral):
    files = D0 / "frozen_splits"
    frozen_hash = read_csv(D0 / "registry/frozen_split_hashes.csv")
    registry = {r["artifact_name"]: sha(D0 / r["artifact_path"]) == r["sha256"] for r in frozen_hash}
    assert all(registry.values()), "历史划分注册哈希不一致"
    smart_index = {r["record_id"]: r for r in included}
    oral_index = {r["image"]: r for r in core}
    oral_groups = group(core, "sha")
    mappings = {p: {} for p in ("ai", "ap", "br", "bg", "bd", "C3_smart", "C3_oraltrid")}
    records = []
    matrix = {}
    for seed in SEEDS:
        matrix[seed] = {}
        for p in mappings:
            stem = p if p.startswith("C3_") else f'{"smart" if p in ("ai", "ap") else "oraltrid"}_{p}'
            rows = partition_rows(f"{stem}_seed{seed}.csv", smart_index, oral_index)
            mappings[p][seed] = rows
            metrics = partition_stats(rows)
            metrics["near_candidate_cross_set_pairs"] = split_near(rows, near_smart if p in ("ai", "ap", "C3_smart") else near_oral)
            matrix[seed][p] = metrics
            for subset, metrics_subset in metrics["subsets"].items():
                records.append({"historical_seed": seed, "protocol": p, "subset": subset,
                                **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                                   for k, v in metrics_subset.items()}})
        matrix[seed]["C1_shared"] = smart_contrast(mappings["ai"][seed], mappings["ap"][seed])
        assert all(v == 0 for v in matrix[seed]["ap"]["overlap"]["subject"].values())
        assert all(v == 0 for v in matrix[seed]["C3_smart"]["overlap"]["subject"].values())
        assert all(matrix[seed][p]["cross_split_exact_groups"] == 0 for p in ("bg", "bd", "C3_oraltrid"))

        reference = {key: min(grouped, key=lambda r: (r["canonical_relative_path"], r["annotation_relative_path"]))
                     for key, grouped in oral_groups.items()}
        test_groups = [{r["identity"] for r in mappings[p][seed] if r["split"] == "test"} for p in ("br", "bg", "bd", "C3_oraltrid")]
        assert all(keys == test_groups[0] for keys in test_groups)
        ref_selected = {k: reference[k] for k in test_groups[0]}
        br_train = [r for r in mappings["br"][seed] if r["split"] == "train"]
        train_ids, train_paths = set(group(br_train, "identity")), {r["annotation"] for r in br_train}
        ref_name = files / "oraltrid_frozen_test_reference.csv" if seed == 11 else (
            D2 / "intermediate/d2_1_rule_audit" / f"EXPECTED_FIXED_REFERENCE_SEED{seed}.csv")
        saved = read_csv(ref_name)
        selected_path_column = "selected_annotation_path"
        if selected_path_column in saved[0]:
            expected_refs = {r["image_identity_sha256"]: str(path_here(r[selected_path_column])) for r in saved}
        else:
            expected_refs = {r["image_identity_sha256"]: str(ORAL_ROOT / r["selected_reference_relative_path"])
                             for r in saved}
        ref_mismatches = sum(expected_refs.get(k) != r["annotation"] for k, r in ref_selected.items())
        bg_val = defaultdict(list)
        for r in mappings["bg"][seed]:
            if r["split"] == "validation":
                bg_val[r["identity"]].append(r["annotation"])
        raw_selected = {}
        for p in ("br", "bg", "bd"):
            groups = group([r for r in mappings[p][seed] if r["split"] == "test"], "identity")
            raw_selected[p] = {k: min(v, key=lambda r: r["canonical_relative_path"])["annotation"] for k, v in groups.items()}
        reference_metrics = {
            "test_identity_count": len(ref_selected),
            "test_multiversion_count": sum(len(oral_groups[k]) > 1 for k in ref_selected),
            "B_R_train_test_exposed_identities": len(set(ref_selected) & train_ids),
            "canonical_reference_path_present_in_B_R_training": sum(v["annotation"] in train_paths for v in ref_selected.values()),
            "R1_global_rule_vs_historical_final_reference_path_mismatches": ref_mismatches,
            "raw_B_R_vs_global_reference_differences": sum(raw_selected["br"][k] != v["annotation"] for k, v in ref_selected.items()),
            "raw_B_G_vs_global_reference_differences": sum(raw_selected["bg"][k] != v["annotation"] for k, v in ref_selected.items()),
            "raw_B_D_vs_global_reference_differences": sum(raw_selected["bd"][k] != v["annotation"] for k, v in ref_selected.items()),
            "B_G_validation_multiversion": sum(len(v) > 1 for v in bg_val.values()),
            "empty_test_references": sum(r["area"] == 0 for r in ref_selected.values()),
            "test_classes": dict(Counter(r["class_folder"] for r in ref_selected.values())),
            "test_foreground_min_q1_median_q3_max": q([r["area"] for r in ref_selected.values()]),
        }
        assert ref_mismatches == 0 and len(expected_refs) == len(ref_selected), "历史最终参考无法由全池排序重建"
        matrix[seed]["C2_reference"] = reference_metrics
        br = mappings["br"][seed]
        idx = {r["canonical_relative_path"]: r["split"] for r in br}
        matrix[seed]["B_R_to_B_G_records_moved"] = dict(Counter(
            f'{idx[r["canonical_relative_path"]]}_{r["split"]}' for r in mappings["bg"][seed]
            if idx[r["canonical_relative_path"]] != r["split"]))
        smart_target = [r for r in mappings["C3_smart"][seed] if r["split"] == "test"]
        matrix[seed]["C3_SMART_target"] = profile(smart_target, "category", "subject")
    write_csv("cohort_historical_partition_matrix.csv", records)
    sets = {seed: set(group([r for r in mappings["C3_smart"][seed] if r["split"] == "test"], "subject"))
            for seed in SEEDS}
    targets = {"patient_intersections": {f"{a}_{b}": len(sets[a] & sets[b]) for a, b in combinations(SEEDS, 2)},
               "patient_union": len(set.union(*sets.values()))}
    return {"registered_hash_matches": registry, "historical_seeds": matrix,
            "C3_SMART_target_disagreements": targets}, mappings


def main():
    smart = read_csv(D0 / "manifests/smart_om_lesion_canonical.csv")
    oral = read_csv(D0 / "manifests/oraltrid_canonical.csv")
    paths = sorted({path_here(r["original_image_path"]) for r in smart if r["original_image_path"]}
                   | {path_here(r["image_path"]) for r in oral})
    with ThreadPoolExecutor(max_workers=6) as pool:
        images = dict(zip(paths, pool.map(inspect_image, paths), strict=True))
    print(f"已检查并解码源图 {len(images)} 个，异常 {sum('error' in v for v in images.values())} 个", flush=True)
    raw, paired, included, smart_stats = audit_smart(images)
    oral_raw, core, oral_stats = audit_oral(images)
    near_smart = near_pairs(paired, paired, images)
    near_oral = near_pairs(oral_raw, oral_raw, images)
    near_cross = near_pairs(paired, oral_raw, images, cross=True)
    smart_path_set = {Path(r["image"]) for r in included}
    oral_path_set = {Path(r["image"]) for r in core}
    paths_by_group = [("SMART-OM", near_smart, paired, paired),
                      ("OralTriD", near_oral, oral_raw, oral_raw),
                      ("CROSS_DATASET", near_cross, paired, oral_raw)]
    near_out = []
    duplicate_metrics = {}
    for label, near, left, right in paths_by_group:
        ia, ib = ({Path(r["image"]): r for r in rows} for rows in (left, right))
        duplicate_metrics[label] = {
            "retrospective_candidate_path_pairs": len(near),
            "zero_phash_and_dhash": sum((p, d) == (0, 0) for p, d, _ in near.values()),
            "different_bytes_same_pixels": sum(px for _, _, px in near.values()),
            "candidate_pairs_both_in_core": sum(
                all(p in eligible for p, eligible in zip((a, b),
                    ((smart_path_set, oral_path_set) if label == "CROSS_DATASET" else
                     (smart_path_set, smart_path_set) if label == "SMART-OM" else (oral_path_set, oral_path_set))))
                for a, b in near),
            "cross_patient_candidate_pairs": sum(
                bool(ia[a]["subject"] and ib[b]["subject"] and ia[a]["subject"] != ib[b]["subject"])
                for a, b in near) if label == "SMART-OM" else None,
        }
        for (a, b), (pd, dd, px) in near.items():
            near_out.append({"dataset_scope": label, "source_csv_row_a": ia[a]["row"], "source_csv_row_b": ib[b]["row"],
                             "phash_distance": pd, "dhash_distance": dd, "same_decoded_pixels": px,
                             "human_adjudication": "UNREVIEWED"})
    write_csv("cohort_near_duplicate_candidates.csv", near_out)
    mask_comparisons = duplicate_masks(paired, True) + duplicate_masks(oral_raw, False)
    write_csv("cohort_duplicate_reference_overlap.csv", mask_comparisons)
    idx_a = group(paired, "sha")
    idx_b = group(oral_raw, "sha")
    duplicate_metrics["CROSS_DATASET"]["same_file_identities"] = len(set(idx_a) & set(idx_b))
    duplicate_metrics["CROSS_DATASET"]["same_decoded_pixel_identities"] = len(set(group(paired, "px")) & set(group(oral_raw, "px")))
    duplicate_metrics["A2_candidates_reverified"] = compare_a2_near(images, paired, oral_raw)
    duplicate_metrics["historic_OralTriD_human_review_count"] = sum(bool(r["human_review_result"].strip()) for r in
        read_csv(A3 / "evidence/oraltrid_near_duplicate_contact_sheet/index.csv"))
    split_stats, mappings = audit_split_integrity(included, core, near_smart, near_oral)
    cache_index = {(r["dataset"], r["record_id"] or r["image_relative_path"]): r
                   for r in read_csv(D0 / "data_validation/frozen_mask_cache_manifest.csv")}
    cache_comparison = Counter()
    for r in included + core:
        key = ("SMART-OM", r["record_id"]) if "record_id" in r else ("OralTriD", r["canonical_relative_path"])
        row = cache_index.get(key)
        if not row:
            cache_comparison["not_linked_by_record_id"] += 1
            continue
        cache_comparison["compared"] += 1
        cache_comparison["foreground_pixels_mismatch"] += abs(
            round(r["area"] * r["width"] * r["height"]) - int(row["foreground_pixels"])) != 0
        cache_comparison["mask_array_hash_mismatch"] += r["mask_hash"] != row["mask_array_sha256"]
        cache_comparison[key[0] + "_compared"] += 1
    from cohort_feasibility import build_feasibility

    feasibility = build_feasibility(included, core, mappings, near_smart, near_oral)
    write_json("cohort_audit_summary.json", {"smart": smart_stats, "oraltrid": oral_stats,
        "duplicates": duplicate_metrics, "splits": split_stats, "frozen_foreground_cache": dict(cache_comparison),
        "feasibility": feasibility})
    print(f"SMART-OM {len(raw)} 原记录、{len(paired)} 配对、{len(included)} 合格。OralTriD {len(oral_raw)} 原记录、{len(core)} 核心。", flush=True)


if __name__ == "__main__":
    main()
