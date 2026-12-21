"""只读核对官方 SMART-OM lesion JSON、未标注原图及官方身份/描述表。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


FIELDS = [
    "dataset", "top_level_category", "original_image_path", "lesion_json_path",
    "record_index", "subject_id_raw", "subject_id_normalized",
    "diagnosis_from_official_metadata", "num_lesion_polygons", "image_width",
    "image_height", "pair_status", "original_sha256",
]
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CATEGORIES = ["01. Normal", "02. Variation from normal", "03. OPMD", "04. Oral Cancer"]
SHEET_NAMES = {
    "02. Variation from normal": "Variation from normal",
    "03. OPMD": "OPMD",
    "04. Oral Cancer": "Oral cancer",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        selected_fields = fields or (list(rows[0]) if rows else ["status"])
        writer = csv.DictWriter(stream, fieldnames=selected_fields)
        writer.writeheader()
        writer.writerows(rows)


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_xlsx(path: Path) -> dict[str, list[dict]]:
    """保留单元格原文与行号；只读 ZIP/XML，不需要安装办公软件。"""
    with ZipFile(path) as package:
        strings = []
        if "xl/sharedStrings.xml" in package.namelist():
            strings = ["".join(item.itertext()) for item in ET.fromstring(package.read("xl/sharedStrings.xml")).findall("m:si", NS)]
        relationships = {
            item.attrib["Id"]: item.attrib["Target"]
            for item in ET.fromstring(package.read("xl/_rels/workbook.xml.rels"))
        }
        sheets = {}
        for sheet in ET.fromstring(package.read("xl/workbook.xml")).findall("m:sheets/m:sheet", NS):
            target = relationships[sheet.attrib[f"{{{REL_NS}}}id"]]
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            rows = []
            for row in ET.fromstring(package.read(target)).findall("m:sheetData/m:row", NS):
                cells = {}
                for cell in row:
                    node = cell.find("m:v", NS)
                    value = node.text if node is not None else ""
                    if cell.attrib.get("t") == "s":
                        value = strings[int(value)]
                    elif cell.attrib.get("t") == "inlineStr":
                        value = "".join(cell.find("m:is", NS).itertext())
                    cells[re.sub(r"\d+", "", cell.attrib["r"])] = value or ""
                if any(value.strip() for value in cells.values()):
                    rows.append({"row": int(row.attrib["r"]), "cells": cells})
            sheets[sheet.attrib["name"]] = rows
        return sheets


def normalize_subject(raw: str) -> str:
    """身份字符串只统一数字段前导零，保留官方后缀与结构。"""
    return re.sub(r"\d+", lambda match: str(int(match.group())), raw)


def extract_identifier(stem: str) -> tuple[str, str]:
    special = re.match(r"^(SMITA_R_\d+)(?:\b|_)", stem)
    if special:
        return special.group(1), "R"
    normal = re.match(r"^(SMITA\d+(?:-\d+)?)(?:_([RW]))?(?:_|-|$)", stem)
    return (normal.group(1), normal.group(2) or "") if normal else ("", "")


def descriptor_key(raw: str) -> str:
    value = raw.strip()
    if re.fullmatch(r"\d+\.0", value):
        value = value[:-2]
    return value.casefold()


def column_number(value: str) -> int:
    answer = 0
    for char in value:
        answer = answer * 26 + ord(char) - 64
    return answer


def run(a2: Path, output: Path) -> dict:
    root = a2 / "extracted/smart_om/SMART-OM.zip/SMART-OM"
    evidence = output / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    (output / "reports").mkdir(parents=True, exist_ok=True)
    metadata_path = root / "Metadata/Patient_s Metadata.xlsx"
    descriptor_path = root / "Descriptors/03. Descriptors_for_lesion_annotation.xlsx"
    metadata = read_xlsx(metadata_path)
    descriptor_sheets = read_xlsx(descriptor_path)
    metadata_index = defaultdict(list)
    for row in metadata["Demographics & personal history"]:
        raw = row["cells"].get("B", "").strip()
        if raw.startswith("SMITA") and raw != "SMITA_ID":
            metadata_index[normalize_subject(raw)].append({"row": row["row"], "raw": raw})
    metadata_conflicts = [
        {"normalized_metadata_id": key, "raw_ids": json.dumps([r["raw"] for r in rows]),
         "demographics_rows": json.dumps([r["row"] for r in rows]), "reason": "DUPLICATE_OFFICIAL_SMITA_ID"}
        for key, rows in sorted(metadata_index.items()) if len(rows) > 1
    ]
    descriptors = defaultdict(list)
    for category, sheet in SHEET_NAMES.items():
        for row in descriptor_sheets[sheet]:
            cells = row["cells"]
            if row["row"] == 1 or not cells.get("B", "").strip():
                continue
            labels = [{"column": col, "value": value} for col, value in sorted(cells.items(), key=lambda pair: column_number(pair[0])) if column_number(col) >= 3 and value.strip()]
            descriptors[(category, descriptor_key(cells["B"]))].append({
                "sheet": sheet, "row": row["row"], "file_name_raw": cells["B"], "labels": labels,
            })

    originals = sorted(path for path in root.glob("*/01. Unannotated/**/*") if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    index = defaultdict(list)
    size_index = defaultdict(list)
    subject_sites = defaultdict(set)
    for path in originals:
        index[path.name.casefold()].append(path)
        size_index[path.stat().st_size].append(path)
        raw, site = extract_identifier(path.stem)
        if raw and site:
            subject_sites[normalize_subject(raw)].add(site)
    image_cache = {}

    def image_info(path: Path) -> dict:
        if path not in image_cache:
            with Image.open(path) as image:
                width, height = image.size
                image.load()
            image_cache[path] = {"width": width, "height": height, "sha256": digest(path), "size": path.stat().st_size}
        return image_cache[path]

    canonical = []
    pairing_evidence = []
    subject_evidence = []
    descriptor_evidence = []
    annotation_sources = []
    shape_counts = Counter()
    json_paths = sorted(root.glob("*/04. Lesion annotation/**/*.json"))
    for json_path in json_paths:
        document = json.loads(json_path.read_text(encoding="utf-8-sig"))
        records = document.get("_via_img_metadata")
        if not isinstance(records, dict):
            raise ValueError(f"Not an official VIA image metadata mapping: {json_path}")
        category = json_path.relative_to(root).parts[0]
        annotation_sources.append({"path": str(json_path), "sha256": digest(json_path), "records": len(records)})
        for record_index, (record_key, record) in enumerate(records.items(), start=1):
            reference = str(record["filename"])
            declared_size = int(record["size"])
            matches = index.get(Path(reference).name.casefold(), [])
            exact_matches = [path for path in matches if path.stat().st_size == declared_size]
            same_category = [path for path in exact_matches if path.relative_to(root).parts[0] == category]
            selected = None
            flags = []
            if same_category:
                if len(same_category) == 1:
                    selected = same_category[0]
                    pair_status = "PAIRED_EXACT_FILENAME_SIZE"
                else:
                    pair_status = "UNRESOLVED_MULTIPLE_ORIGINALS"
            elif len(exact_matches) == 1:
                selected = exact_matches[0]
                pair_status = "PAIRED_CROSS_CATEGORY_FILENAME_SIZE"
                flags.append("ORIGINAL_CATEGORY_DIFFERS_FROM_JSON_CATEGORY")
            elif len(exact_matches) > 1:
                pair_status = "UNRESOLVED_MULTIPLE_ORIGINALS"
            elif len(matches) == 1:
                selected = matches[0]
                pair_status = "UNRESOLVED_SIZE_MISMATCH"
                flags.append("SAME_NAME_ORIGINAL_HAS_DIFFERENT_BYTES")
            elif matches:
                pair_status = "UNRESOLVED_MULTIPLE_ORIGINALS"
            else:
                pair_status = "MISSING_ORIGINAL"

            # 文件名与长度各指向不同原图时，不依据数字或相似名称替换。
            size_candidates = size_index.get(declared_size, []) if not exact_matches else []
            if not exact_matches and matches and size_candidates:
                selected = None
                pair_status = "UNRESOLVED_FILENAME_SIZE_CONFLICT"
                flags.append("FILENAME_AND_SIZE_POINT_TO_DIFFERENT_IMAGES")

            regions = record.get("regions", [])
            regions = list(regions.values()) if isinstance(regions, dict) else regions
            polygons = []
            malformed_polygons = 0
            for region in regions:
                shape = region.get("shape_attributes", {})
                shape_counts[shape.get("name", "UNKNOWN")] += 1
                if shape.get("name") == "polygon":
                    polygons.append(shape)
                    xs, ys = shape.get("all_points_x", []), shape.get("all_points_y", [])
                    if len(xs) < 3 or len(xs) != len(ys):
                        malformed_polygons += 1
            info = image_info(selected) if selected else {}
            out_of_bounds = 0
            if info:
                for polygon in polygons:
                    if any(x < 0 or x > info["width"] for x in polygon.get("all_points_x", [])) or any(y < 0 or y > info["height"] for y in polygon.get("all_points_y", [])):
                        out_of_bounds += 1
            if out_of_bounds:
                flags.append("POLYGON_COORDINATES_OUTSIDE_IMAGE_EXTENT")
                if pair_status == "UNRESOLVED_SIZE_MISMATCH":
                    pair_status = "UNRESOLVED_SIZE_AND_COORDINATE_MISMATCH"
                elif pair_status.startswith("PAIRED_"):
                    pair_status += "_COORDINATE_WARNING"
            if len(regions) != len(polygons):
                flags.append("NON_POLYGON_REGIONS_PRESENT")
            if record_key != reference + str(declared_size):
                flags.append("VIA_RECORD_KEY_DISAGREES_WITH_FILENAME_SIZE_FIELDS")

            raw, capture_site = extract_identifier(Path(reference).stem)
            project_raw, project_site = extract_identifier(json_path.stem)
            subject_source = "VIA_RECORD_FILENAME"
            if not raw and project_raw.startswith("SMITA_R_"):
                raw, capture_site = project_raw, project_site
                subject_source = "OFFICIAL_SMITA_JSON_PROJECT_IDENTIFIER"
            subject_raw = raw
            subject_normalized = ""
            subject_state = "NO_VERIFIABLE_SUBJECT_IDENTIFIER"
            metadata_candidates = []
            if category == "04. Oral Cancer":
                subject_raw = ""
                subject_state = "ORAL_CANCER_FILE_IDENTIFIER_IS_NOT_VERIFIED_PATIENT_ID"
            elif raw:
                base = normalize_subject(raw)
                explicit_site_key = base + "_" + capture_site if capture_site and not raw.startswith("SMITA_R_") else ""
                chosen_key = explicit_site_key if explicit_site_key in metadata_index else base
                metadata_candidates = metadata_index.get(chosen_key, [])
                if explicit_site_key in metadata_index:
                    # 后缀只来自官方 SMITA_ID 单元格，不通过地点自行创造患者身份。
                    subject_raw = raw + "_" + capture_site
                if project_raw and normalize_subject(project_raw) != base:
                    subject_state = "RECORD_AND_JSON_PROJECT_SUBJECT_CONFLICT"
                    flags.append(subject_state)
                elif len(metadata_candidates) > 1:
                    subject_state = "OFFICIAL_METADATA_IDENTIFIER_NOT_UNIQUE"
                elif not metadata_candidates:
                    subject_state = "OFFICIAL_SMITA_IDENTIFIER_WITHOUT_METADATA_ROW"
                elif len(subject_sites.get(base, set())) > 1 and base + "_W" not in metadata_index and not raw.startswith("SMITA_R_"):
                    subject_state = "R_W_COLLISION_WITHOUT_OFFICIAL_DISAMBIGUATION"
                else:
                    subject_normalized = normalize_subject(subject_raw)
                    subject_state = "VERIFIED_UNIQUE_OFFICIAL_METADATA_IDENTIFIER"
            if subject_state != "VERIFIED_UNIQUE_OFFICIAL_METADATA_IDENTIFIER":
                flags.append(subject_state)

            metadata_key = descriptor_key(Path(reference).stem)
            descriptor_matches = descriptors.get((category, metadata_key), [])
            descriptor_status = "EXACT_OFFICIAL_DESCRIPTOR_FILENAME"
            if not descriptor_matches and project_raw.startswith("SMITA_R_"):
                # 两个旧式 record 名通过 JSON 的完整官方 SMITA 标识链接描述表。
                body = re.sub(r"^\d+\s*-\s*", "", Path(reference).stem)
                special_key = descriptor_key(project_raw + " - " + body)
                descriptor_matches = descriptors.get((category, special_key), [])
                descriptor_status = "OFFICIAL_SMITA_PROJECT_PLUS_RECORD_SITE"
            diagnosis = ""
            if len(descriptor_matches) == 1:
                diagnosis = " | ".join(dict.fromkeys(item["value"].strip() for item in descriptor_matches[0]["labels"]))
            elif len(descriptor_matches) > 1:
                descriptor_status = "AMBIGUOUS_OFFICIAL_DESCRIPTOR_FILENAME"
            else:
                descriptor_status = "NO_EXACT_OFFICIAL_DESCRIPTOR_FILENAME"
            row = {
                "dataset": "SMART-OM", "top_level_category": category,
                "original_image_path": str(selected) if selected else "",
                "lesion_json_path": str(json_path), "record_index": record_index,
                "subject_id_raw": subject_raw, "subject_id_normalized": subject_normalized,
                "diagnosis_from_official_metadata": diagnosis,
                "num_lesion_polygons": len(polygons), "image_width": info.get("width", ""),
                "image_height": info.get("height", ""), "pair_status": pair_status,
                "original_sha256": info.get("sha256", ""),
            }
            canonical.append(row)
            common = {"lesion_json_path": str(json_path), "record_index": record_index, "record_key": record_key, "reference_filename": reference}
            pairing_evidence.append({
                **common, "top_level_category": category, "declared_image_bytes": declared_size,
                "original_image_path": row["original_image_path"], "actual_image_bytes": info.get("size", ""),
                "pair_status": pair_status, "same_name_original_candidates": json.dumps([str(p) for p in matches], ensure_ascii=False),
                "same_size_original_candidates_when_unresolved": json.dumps([str(p) for p in size_candidates], ensure_ascii=False),
                "num_regions": len(regions), "num_polygons": len(polygons), "malformed_polygons": malformed_polygons,
                "out_of_bounds_polygons": out_of_bounds, "flags": " | ".join(flags),
            })
            subject_evidence.append({
                **common, "subject_id_raw": subject_raw, "subject_id_normalized": subject_normalized,
                "raw_identifier_from_record": raw, "raw_identifier_from_json_project": project_raw,
                "capture_site": capture_site, "subject_source": subject_source, "subject_status": subject_state,
                "metadata_path": str(metadata_path), "metadata_sheet": "Demographics & personal history",
                "official_metadata_candidates": json.dumps(metadata_candidates, ensure_ascii=False),
            })
            descriptor_evidence.append({
                **common, "descriptor_path": str(descriptor_path), "descriptor_status": descriptor_status,
                "official_descriptor_rows": json.dumps(descriptor_matches, ensure_ascii=False),
                "diagnosis_from_official_metadata": diagnosis,
                "num_lesion_polygons": len(polygons),
                "official_descriptor_label_cell_count": len(descriptor_matches[0]["labels"]) if len(descriptor_matches) == 1 else "",
                "descriptor_polygon_count_agreement": ("MATCH" if len(descriptor_matches[0]["labels"]) == len(polygons) else "DIFFERENT") if len(descriptor_matches) == 1 else "UNRESOLVED_DESCRIPTOR_LINKAGE",
            })

    write_csv(output / "tables/smart_om_lesion_canonical.csv", canonical, FIELDS)
    write_csv(evidence / "smart_om_pairing_evidence.csv", pairing_evidence)
    write_csv(evidence / "smart_om_subject_evidence.csv", subject_evidence)
    write_csv(evidence / "smart_om_descriptor_evidence.csv", descriptor_evidence)
    write_csv(evidence / "smart_om_metadata_id_conflicts.csv", metadata_conflicts)
    unresolved = [row for row in canonical if not row["pair_status"].startswith("PAIRED_")]
    write_csv(evidence / "smart_om_missing_pair_records.csv", unresolved, FIELDS)

    paired = [row for row in canonical if row["pair_status"].startswith("PAIRED_")]
    by_hash = defaultdict(list)
    by_subject = defaultdict(list)
    for row in paired:
        by_hash[row["original_sha256"]].append(row)
    for row in canonical:
        if row["subject_id_normalized"]:
            by_subject[row["subject_id_normalized"]].append(row)
    duplicates = []
    for sha, rows in sorted(by_hash.items()):
        if len(rows) > 1:
            paths = sorted({row["original_image_path"] for row in rows})
            duplicates.append({"original_sha256": sha, "record_count": len(rows), "unique_original_paths": len(paths), "original_paths": json.dumps(paths, ensure_ascii=False), "annotation_records": json.dumps([{k: row[k] for k in ("lesion_json_path", "record_index")} for row in rows], ensure_ascii=False)})
    write_csv(evidence / "smart_om_duplicate_originals.csv", duplicates, ["original_sha256", "record_count", "unique_original_paths", "original_paths", "annotation_records"])
    cross_category = []
    for subject, rows in sorted(by_subject.items()):
        categories = sorted({row["top_level_category"] for row in rows})
        if len(categories) > 1:
            cross_category.append({"subject_id_normalized": subject, "subject_id_raw_values": " | ".join(sorted({row["subject_id_raw"] for row in rows})), "top_level_categories": " | ".join(categories), "record_count": len(rows), "paired_records": sum(row["pair_status"].startswith("PAIRED_") for row in rows)})
    write_csv(evidence / "smart_om_cross_category_subjects.csv", cross_category, ["subject_id_normalized", "subject_id_raw_values", "top_level_categories", "record_count", "paired_records"])

    category_summary = []
    for category in CATEGORIES:
        rows = [row for row in canonical if row["top_level_category"] == category]
        confirmed = [row for row in rows if row["pair_status"].startswith("PAIRED_")]
        category_summary.append({
            "top_level_category": category, "records": len(rows), "paired_records": len(confirmed),
            "unique_original_paths": len({row["original_image_path"] for row in confirmed}),
            "unique_original_sha256": len({row["original_sha256"] for row in confirmed}),
            "reliable_subjects": len({row["subject_id_normalized"] for row in rows if row["subject_id_normalized"]}),
            "polygons": sum(row["num_lesion_polygons"] for row in rows),
            "unresolved_pairs": len(rows) - len(confirmed),
        })
    write_csv(evidence / "smart_om_counts_by_category.csv", category_summary)
    diagnosis_counts = Counter()
    diagnosis_polygon_counts = Counter()
    for row, descriptor in zip(canonical, descriptor_evidence):
        if row["diagnosis_from_official_metadata"]:
            for label in row["diagnosis_from_official_metadata"].split(" | "):
                diagnosis_counts[label] += 1
            for item in json.loads(descriptor["official_descriptor_rows"])[0]["labels"]:
                diagnosis_polygon_counts[item["value"].strip()] += 1
    diagnosis_table = [{"official_diagnosis_raw_trimmed": label, "records_with_diagnosis": count, "official_descriptor_label_cells": diagnosis_polygon_counts[label]} for label, count in sorted(diagnosis_counts.items())]
    write_csv(evidence / "smart_om_counts_by_official_diagnosis.csv", diagnosis_table)

    summary = {
        "dataset": "SMART-OM", "record_index_basis": "1-based insertion order in _via_img_metadata",
        "lesion_json_files": len(json_paths), "lesion_annotation_records": len(canonical),
        "paired_original_records": len(paired), "unique_paired_original_paths": len({row["original_image_path"] for row in paired}),
        "unique_paired_original_sha256": len(by_hash),
        "located_same_name_or_verified_original_paths": len({row["original_image_path"] for row in canonical if row["original_image_path"]}),
        "unique_reliable_subjects": len(by_subject),
        "unique_reliable_subjects_in_paired_records": len({row["subject_id_normalized"] for row in paired if row["subject_id_normalized"]}),
        "records_with_reliable_subject": sum(bool(row["subject_id_normalized"]) for row in canonical),
        "records_without_reliable_subject": sum(not bool(row["subject_id_normalized"]) for row in canonical),
        "polygons": sum(row["num_lesion_polygons"] for row in canonical),
        "polygons_in_verified_pairs": sum(row["num_lesion_polygons"] for row in paired),
        "shape_type_counts": dict(shape_counts), "missing_original_records": sum(row["pair_status"] == "MISSING_ORIGINAL" for row in canonical),
        "unresolved_pair_records": len(unresolved), "blank_original_path_records": sum(not row["original_image_path"] for row in canonical),
        "pair_status_counts": dict(Counter(row["pair_status"] for row in canonical)),
        "subject_status_counts": dict(Counter(row["subject_status"] for row in subject_evidence)),
        "descriptor_status_counts": dict(Counter(row["descriptor_status"] for row in descriptor_evidence)),
        "records_with_official_diagnosis": sum(bool(row["diagnosis_from_official_metadata"]) for row in canonical),
        "records_without_official_diagnosis": sum(not row["diagnosis_from_official_metadata"] for row in canonical),
        "duplicate_original_hash_groups": len(duplicates), "duplicate_original_hash_group_records": sum(row["record_count"] for row in duplicates),
        "duplicate_extra_records_after_hash_dedup": len(paired) - len(by_hash),
        "subjects_occurring_in_multiple_top_level_categories": len(cross_category),
        "official_metadata_duplicate_subject_keys": len(metadata_conflicts),
        "coordinate_out_of_bounds_records": sum(row["out_of_bounds_polygons"] > 0 for row in pairing_evidence),
        "descriptor_polygon_count_mismatch_records": sum(row["descriptor_polygon_count_agreement"] == "DIFFERENT" for row in descriptor_evidence),
        "malformed_polygon_records": sum(row["malformed_polygons"] > 0 for row in pairing_evidence),
        "category_counts": category_summary, "official_diagnosis_counts": diagnosis_table,
    }
    dump_json(evidence / "smart_om_summary.json", summary)
    dump_json(evidence / "smart_om_source_provenance.json", {
        "input_root": str(root), "annotation_scope": "*/04. Lesion annotation/**/*.json only",
        "original_scope": "*/01. Unannotated/**/*.{jpg,jpeg,png} only",
        "input_files": [{"path": str(path), "sha256": digest(path)} for path in (metadata_path, descriptor_path)],
        "annotation_files": annotation_sources,
        "normalization_policy": "Only leading zeros in official subject identifiers are normalized; explicit official suffixes retained; ambiguous identities leave normalized ID empty.",
        "diagnosis_policy": "Only image-level lesion descriptor rows with unambiguous official file-name linkage; multiple diagnosis values joined in descriptor-column order; outer whitespace trimmed, spelling/case retained.",
        "coordinate_policy": "Raw image decoded dimensions; continuous polygon extent 0 <= x <= width and 0 <= y <= height; no resize, clipping or polygon conversion.",
    })
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--a2-root", type=Path, default=Path(__file__).resolve().parents[2] / "A2_dataset_audit")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = run(args.a2_root.resolve(), args.output.resolve())
    print(json.dumps({key: value for key, value in result.items() if key not in {"official_diagnosis_counts", "category_counts"}}, ensure_ascii=False, indent=2))
