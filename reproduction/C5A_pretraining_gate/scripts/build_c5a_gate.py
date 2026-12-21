#!/usr/bin/env python3
"""C.5A 本地数据结构、划分空跑和图像身份审核；不训练模型。"""
from __future__ import annotations

import csv, hashlib, json, math, random, statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
A2, A3, OUT = ROOT / "A2_dataset_audit", ROOT / "A3_data_canonicalization", ROOT / "C5A_pretraining_gate"
SMART_CSV = A3 / "tables/smart_om_lesion_canonical.csv"
ORAL_CSV = A3 / "tables/oraltrid_canonical.csv"
ORAL_DUP_CSV = A3 / "tables/oraltrid_duplicate_annotation_comparison.csv"
ORAL_NEAR_INDEX = A3 / "evidence/oraltrid_near_duplicate_contact_sheet/index.csv"
SEEDS, SPLITS = (11, 23, 37), ("train", "validation", "test")
RATIOS = {"train": .6, "validation": .2, "test": .2}
SMART_CATS = ("02. Variation from normal", "03. OPMD", "04. Oral Cancer")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rel(path, dataset):
    parts = Path(path).parts
    for i, part in enumerate(parts):
        if part == dataset and i and parts[i - 1] == dataset + ".zip":
            return Path(*parts[i + 1:]).as_posix()
    return Path(path).name


def paired(status):
    return status.startswith("PAIRED_")


def smart_id(row):
    return f"SMART-OM::{rel(row['lesion_json_path'], 'SMART-OM')}#record={row['record_index']}"


def smart_regions(record):
    regions = record.get("regions", [])
    return list(regions.values()) if isinstance(regions, dict) else regions if isinstance(regions, list) else []


def assess_polygons(record, width, height):
    polygons, polyline = [], False
    for region in smart_regions(record):
        shape = region.get("shape_attributes", {}) or {}
        kind = str(shape.get("name", "")).casefold()
        if kind == "polygon":
            polygons.append(shape)
        elif kind == "polyline":
            polyline = True
    if not polygons:
        return 0, polyline, "NO_POLYGON", False, "NO_VALID_CLOSED_POLYGON"
    if not width or not height:
        return 0, polyline, "NOT_ASSESSABLE", False, "IMAGE_DIMENSIONS_UNAVAILABLE"
    canvas, states, valid = Image.new("1", (width, height), 0), [], 0
    draw = ImageDraw.Draw(canvas)
    for shape in polygons:
        xs, ys = shape.get("all_points_x", []), shape.get("all_points_y", [])
        if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) < 3 or len(xs) != len(ys):
            states.append("INVALID_MALFORMED")
            continue
        try:
            pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
        except (TypeError, ValueError, OverflowError):
            states.append("INVALID_NONFINITE")
            continue
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts):
            states.append("INVALID_NONFINITE")
            continue
        if len(set(pts)) < 3:
            states.append("INVALID_DEGENERATE")
            continue
        overflow = max(0, -min(x for x, _ in pts), max(x for x, _ in pts) - width,
                      -min(y for _, y in pts), max(y for _, y in pts) - height)
        if overflow > 1:
            states.append("INVALID_SEVERE_OUT_OF_BOUNDS")
            continue
        draw.polygon(pts, fill=1)
        valid += 1
        states.append("VALID_MINOR_EDGE_EXCURSION_LE_1PX" if overflow else "VALID")
    invalid = sorted(s for s in states if s.startswith("INVALID_"))
    coordinate = invalid[0] if invalid else (
        "VALID_MINOR_EDGE_EXCURSION_LE_1PX" if "VALID_MINOR_EDGE_EXCURSION_LE_1PX" in states else "VALID")
    mask_ok = valid > 0 and canvas.getbbox() is not None
    reason = "BINARY_MASK_EMPTY_OR_UNCONVERTIBLE" if not mask_ok else ("INVALID_POLYGON_PRESENT" if invalid else "")
    return (valid if mask_ok else 0), polyline, coordinate, mask_ok, reason


def build_smart_eligibility():
    source = read_csv(SMART_CSV)
    docs, images, rows = {}, {}, []
    for src in source:
        ann = Path(src["lesion_json_path"])
        if ann not in docs:
            d = json.loads(ann.read_text(encoding="utf-8-sig"))
            docs[ann] = list(d.get("_via_img_metadata", {}).values())
        i = int(src["record_index"]) - 1
        if i < 0 or i >= len(docs[ann]):
            raise ValueError(f"VIA record index invalid: {ann} #{i+1}")
        record = docs[ann][i]
        image = Path(src["original_image_path"]) if src["original_image_path"] else None
        key = str(image) if image else ""
        if key and key not in images:
            try:
                with Image.open(image) as im:
                    im.load()
                    w, h = im.size
                images[key] = {"readable": True, "w": w, "h": h, "sha": sha(image)}
            except Exception as exc:
                images[key] = {"readable": False, "w": None, "h": None, "sha": "", "error": type(exc).__name__}
        info = images.get(key, {})
        readable, actual = bool(info.get("readable")), info.get("sha", "")
        if readable:
            nvalid, polyline, coord, mask_ok, note = assess_polygons(record, info["w"], info["h"])
        else:
            polyline = any((r.get("shape_attributes", {}) or {}).get("name") == "polyline" for r in smart_regions(record))
            nvalid, coord, mask_ok, note = 0, "NOT_ASSESSABLE", False, "IMAGE_NOT_READABLE"
        subject = src["subject_id_normalized"].strip()
        paired_ok = paired(src["pair_status"]) and image is not None and image.is_file()
        hash_ok = bool(actual and src["original_sha256"] and actual == src["original_sha256"])
        reasons = []
        if not paired_ok: reasons.append("ORIGINAL_IMAGE_PAIR_NOT_CONFIRMED")
        if not readable: reasons.append("ORIGINAL_IMAGE_UNREADABLE")
        if nvalid < 1: reasons.append("NO_VALID_CLOSED_POLYGON")
        if coord.startswith("INVALID_"): reasons.append("SEVERE_OR_UNRESOLVED_POLYGON_COORDINATE_ANOMALY")
        if not mask_ok: reasons.append("BINARY_MASK_NOT_CONVERTIBLE")
        if not subject: reasons.append("SUBJECT_ID_NOT_RELIABLE")
        if not hash_ok: reasons.append("ORIGINAL_IMAGE_IDENTITY_NOT_VERIFIED_BY_SHA256")
        rows.append({
            "record_id": smart_id(src), "original_image_path": src["original_image_path"],
            "lesion_annotation_path": src["lesion_json_path"], "original_sha256": actual or src["original_sha256"],
            "subject_id_raw": src["subject_id_raw"], "subject_id_normalized": subject,
            "subject_id_reliable": "YES" if subject else "NO",
            "official_diagnosis": src["diagnosis_from_official_metadata"],
            "top_level_category": src["top_level_category"], "num_valid_polygons": nvalid,
            "has_polyline": "YES" if polyline else "NO", "polygon_coordinate_valid": coord,
            "pair_status": src["pair_status"], "exact_duplicate_group": "",
            "eligible_for_patient_experiment": "NO" if reasons else "YES",
            "exclusion_reason": "|".join(dict.fromkeys(reasons)),
            "STRUCTURALLY_ELIGIBLE": "NO" if reasons else "YES",
            "image_readable": "YES" if readable else "NO",
            "binary_mask_convertible": "YES" if mask_ok else "NO",
            "original_image_identity_explicit": "YES" if hash_ok else "NO",
            "polygon_assessment_note": note, "_sha": actual,
        })
    counts = Counter(r["_sha"] for r, src in zip(rows, source) if r["_sha"] and paired(src["pair_status"]))
    for row in rows:
        if row["_sha"] and counts[row["_sha"]] > 1:
            row["exact_duplicate_group"] = "smart_sha256_" + row["_sha"]
        row.pop("_sha")
    fields = ["record_id", "original_image_path", "lesion_annotation_path", "original_sha256",
              "subject_id_raw", "subject_id_normalized", "subject_id_reliable", "official_diagnosis",
              "top_level_category", "num_valid_polygons", "has_polyline", "polygon_coordinate_valid",
              "pair_status", "exact_duplicate_group", "eligible_for_patient_experiment", "exclusion_reason",
              "STRUCTURALLY_ELIGIBLE", "image_readable", "binary_mask_convertible",
              "original_image_identity_explicit", "polygon_assessment_note"]
    write_csv(OUT / "tables/smart_om_experiment_eligibility.csv", rows, fields)
    return rows, source


def alloc(n):
    exact = {k: n*v for k, v in RATIOS.items()}
    out = {k: math.floor(v) for k, v in exact.items()}
    left = n - sum(out.values())
    order = sorted(RATIOS, key=lambda k: (-(exact[k]-out[k]), list(RATIOS).index(k)))
    for k in order[:left]:
        out[k] += 1
    return out


def stratified(rows, seed, class_key, stable_key):
    rng, groups, output = random.Random(seed), defaultdict(list), []
    for row in rows:
        groups[row[class_key]].append(row)
    for cls, values in sorted(groups.items()):
        values = sorted(values, key=lambda r: r[stable_key])
        rng.shuffle(values)
        sizes = alloc(len(values))
        a, b = sizes["train"], sizes["train"] + sizes["validation"]
        for i, row in enumerate(values):
            output.append((row, "train" if i < a else "validation" if i < b else "test"))
    return output


def assign_patients(rows, seed):
    patients = defaultdict(list)
    for row in rows:
        patients[row["subject_id_normalized"]].append(row)
    if len(patients) < 3:
        return {}
    cats = sorted({r["top_level_category"] for r in rows})
    ncat = Counter(c for values in patients.values() for c in {r["top_level_category"] for r in values})
    info, total_cat = {}, Counter(r["top_level_category"] for r in rows)
    for p, values in patients.items():
        cc = Counter(r["top_level_category"] for r in values)
        info[p] = (len(values), cc, sum(1/max(1, ncat[c]) for c in cc))
    target_n = {s: len(rows)*RATIOS[s] for s in SPLITS}
    target_p = {s: len(patients)*RATIOS[s] for s in SPLITS}
    target_c = {s: {c: total_cat[c]*RATIOS[s] for c in cats} for s in SPLITS}

    def score(n, p, c):
        val = 0.0
        for s in SPLITS:
            val += ((n[s]-target_n[s])/max(1, target_n[s]))**2
            val += .7*((p[s]-target_p[s])/max(1, target_p[s]))**2
            for cat in cats:
                t = target_c[s][cat]
                val += 1.5*((c[s][cat]-t)/max(1, t))**2
        return val

    master, names, best, best_score = random.Random(seed), sorted(patients), {}, float("inf")
    for attempt in range(500):
        rng = random.Random(master.randrange(2**63)+attempt)
        jitter = {p: rng.random() for p in names}
        order = sorted(names, key=lambda p: (-info[p][2], -info[p][0], jitter[p], p))
        forced = list(SPLITS); rng.shuffle(forced)
        assignment, n, p = {}, Counter(), Counter()
        c = {s: Counter() for s in SPLITS}
        for i, patient in enumerate(order):
            size, cc, _ = info[patient]
            choices = [forced[i]] if i < 3 else list(SPLITS)
            rng.shuffle(choices)
            candidates = []
            for s in choices:
                n[s] += size; p[s] += 1; c[s].update(cc)
                val = score(n, p, c)
                n[s] -= size; p[s] -= 1; c[s].subtract(cc)
                candidates.append((val, rng.random(), s))
            chosen = min(candidates)[2]
            assignment[patient] = chosen
            n[chosen] += size; p[chosen] += 1; c[chosen].update(cc)
        final = score(n, p, c)
        if final < best_score:
            best, best_score = assignment, final
    return best


def smart_metrics(rows):
    patients = {s: {r["subject_id"] for r in rows if r["split"] == s and r["subject_id"]} for s in SPLITS}
    test = [r for r in rows if r["split"] == "test"]
    exposed = [r for r in test if r["subject_id"] in patients["train"]]
    return {
        "train_val_patient_overlap": len(patients["train"] & patients["validation"]),
        "train_test_patient_overlap": len(patients["train"] & patients["test"]),
        "val_test_patient_overlap": len(patients["validation"] & patients["test"]),
        "TEST_PATIENT_OVERLAP_COUNT": len(patients["train"] & patients["test"]),
        "TEST_PATIENT_COUNT": len(patients["test"]),
        "test_patient_exposure_rate": len(exposed)/len(test) if test else "UNKNOWN",
        "test_image_count": len(test), "test_exposed_image_count": len(exposed),
        "patient_count_by_split": {s: len(patients[s]) for s in SPLITS},
        "record_count_by_split": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
    }


def smart_splits(rows):
    eligible = [r for r in rows if r["STRUCTURALLY_ELIGIBLE"] == "YES"]
    ph, pr, pc = defaultdict(set), defaultdict(list), defaultdict(lambda: defaultdict(set))
    for r in eligible:
        p = r["subject_id_normalized"]
        ph[p].add(r["original_sha256"]); pr[p].append(r); pc[p][r["top_level_category"]].add(r["original_sha256"])
    matrix = []
    names = {"02. Variation from normal": "variation_count", "03. OPMD": "opmd_count", "04. Oral Cancer": "oral_cancer_count"}
    for p in sorted(pr):
        row = {"subject_id": p}
        for cat, col in names.items(): row[col] = len(pc[p].get(cat, set()))
        row["total_images"], row["num_categories"], row["eligible_records"] = len(ph[p]), sum(bool(pc[p].get(c)) for c in names), len(pr[p])
        matrix.append(row)
    write_csv(OUT/"tables/smart_om_patient_category_matrix.csv", matrix,
              ["subject_id", "variation_count", "opmd_count", "oral_cancer_count", "total_images", "num_categories", "eligible_records"])
    ai, ap = {}, {}
    for seed in SEEDS:
        a = []
        for r, split in stratified(eligible, seed, "top_level_category", "record_id"):
            a.append({"image_path": r["original_image_path"], "subject_id": r["subject_id_normalized"],
                      "category": r["top_level_category"], "split": split, "split_seed": seed,
                      "record_id": r["record_id"], "image_identity_sha256": r["original_sha256"]})
        write_csv(OUT/f"tables/splits/smart_ai_seed{seed}.csv", a,
                  ["image_path","subject_id","category","split","split_seed","record_id","image_identity_sha256"])
        ai[seed] = smart_metrics(a)
        assignment = assign_patients(eligible, seed)
        p_rows = [{"image_path":r["original_image_path"],"subject_id":r["subject_id_normalized"],
                   "category":r["top_level_category"],"split":assignment.get(r["subject_id_normalized"],"UNKNOWN"),
                   "split_seed":seed,"record_id":r["record_id"],"image_identity_sha256":r["original_sha256"]} for r in eligible]
        write_csv(OUT/f"tables/splits/smart_ap_seed{seed}.csv", p_rows,
                  ["image_path","subject_id","category","split","split_seed","record_id","image_identity_sha256"])
        ap[seed] = smart_metrics(p_rows)
    exclusions = Counter(reason for r in rows if r["STRUCTURALLY_ELIGIBLE"] != "YES"
                         for reason in r["exclusion_reason"].split("|") if reason)
    paired_rows = [r for r in rows if paired(r["pair_status"])]
    sizes = [len(v) for v in ph.values()]
    return {
        "total_lesion_records":len(rows),"confirmed_pair_records":len(paired_rows),
        "unique_confirmed_pair_paths":len({r["original_image_path"] for r in paired_rows if r["original_image_path"]}),
        "unique_confirmed_pair_sha256":len({r["original_sha256"] for r in paired_rows if r["original_sha256"]}),
        "structurally_eligible_records":len(eligible),
        "unique_eligible_image_paths":len({r["original_image_path"] for r in eligible}),
        "unique_eligible_sha256_images":len({r["original_sha256"] for r in eligible if r["original_sha256"]}),
        "eligible_records_with_reliable_subject":sum(r["subject_id_reliable"]=="YES" for r in eligible),
        "unique_reliable_patients":len(ph),"image_counts":sizes,
        "image_stats":{"min":min(sizes) if sizes else "UNKNOWN","median":statistics.median(sizes) if sizes else "UNKNOWN",
                       "mean":round(statistics.mean(sizes),3) if sizes else "UNKNOWN","max":max(sizes) if sizes else "UNKNOWN"},
        "patients_with_1_image":sum(x==1 for x in sizes),"patients_with_ge_2_images":sum(x>=2 for x in sizes),
        "patients_with_ge_3_images":sum(x>=3 for x in sizes),"patients_with_ge_5_images":sum(x>=5 for x in sizes),
        "categories":dict(Counter(r["top_level_category"] for r in eligible)),
        "exclusions":dict(exclusions),"ai":ai,"ap":ap,
    }


def fmt(x):
    return f"{x:.3f}".rstrip("0").rstrip(".") if isinstance(x,float) else str(x)


def write_smart_reports(s):
    n = s["unique_reliable_patients"]
    multi = s["patients_with_ge_2_images"]/n if n else 0
    rates = [s["ai"][seed]["test_patient_exposure_rate"] for seed in SEEDS]
    ap_test = [s["ap"][seed]["patient_count_by_split"]["test"] for seed in SEEDS]
    grade = ("NOT_FEASIBLE" if n<3 or not all(ap_test) else
             "STRONG" if multi>=.25 and sum(v>=.20 for v in rates)>=2 else
             "MODERATE" if multi>=.10 and sum(v>0 for v in rates)>=2 else "WEAK")
    gate = "FAIL" if grade=="NOT_FEASIBLE" else "PASS" if grade=="STRONG" and all(x>=5 for x in ap_test) else "HOLD"
    s["feasibility"], s["patient_gate"] = grade, gate
    st=s["image_stats"]
    lines=["# SMART-OM 可用患者队列报告","",
           "统计单位为 A3 canonical lesion record。资格要求：确认配对、可解码、原图 SHA-256 与 canonical 一致、至少一个闭合 polygon 可在原尺寸画布转换为非空二值 mask、可靠官方 subject ID。","",
           "坐标规则：有限坐标且至少三个不同顶点。越界不超过 1 px 记轻微警示，在画布上自然截取；越界大于 1 px、数组异常或无法栅格化则排除。annotation 未修改，mask 只在内存中检查。","",
           "## 图像与病灶记录","",
           f"- 总 lesion records：{s['total_lesion_records']}",f"- 确认配对 records：{s['confirmed_pair_records']}",
           f"- 确认配对唯一原图路径：{s['unique_confirmed_pair_paths']}",f"- 确认配对唯一 SHA-256 图像：{s['unique_confirmed_pair_sha256']}",
           f"- STRUCTURALLY_ELIGIBLE records：{s['structurally_eligible_records']}",f"- Eligible 唯一图像路径：{s['unique_eligible_image_paths']}",
           f"- Eligible 唯一 SHA-256 图像：{s['unique_eligible_sha256_images']}","","## 患者","",
           f"- Eligible 且编号可靠的 records：{s['eligible_records_with_reliable_subject']}",f"- 唯一可靠患者：{n}",
           f"- 每患者唯一 SHA-256 图像数：min={st['min']}，median={fmt(st['median'])}，mean={fmt(st['mean'])}，max={st['max']}",
           f"- 1 张 {s['patients_with_1_image']} 人；≥2 张 {s['patients_with_ge_2_images']} 人；≥3 张 {s['patients_with_ge_3_images']} 人；≥5 张 {s['patients_with_ge_5_images']} 人。","",
           "同一患者重复 SHA-256 只计一个图像身份；患者跨类别保留多类别计数。","",
           "## Eligible 类别与排除","","| 顶层类别 | Eligible records |","|---|---:|"]
    lines += [f"| {c} | {s['categories'].get(c,0)} |" for c in SMART_CATS]
    lines += ["","Oral Cancer subject ID 未经官方 metadata 核实，不从文件名推患者身份。诊断是否符合研究终点留待 C.5B。","",
              "排除原因按记录计数：","","| 原因 | 记录数 |","|---|---:|"]
    lines += [f"| {k} | {v} |" for k,v in sorted(s["exclusions"].items())]
    (OUT/"reports/smart_om_patient_cohort_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    rate_text=", ".join(f"seed {seed}={s['ai'][seed]['test_patient_exposure_rate']:.1%}" for seed in SEEDS)
    ap_text=", ".join(f"seed {seed}={s['ap'][seed]['patient_count_by_split']['test']}" for seed in SEEDS)
    text=["# SMART-OM 患者实验可行性","",f"**结构信息量：{grade}**","",
          f"- Eligible pool：{s['structurally_eligible_records']} records、{s['unique_eligible_sha256_images']} 个唯一图像身份。",
          f"- 可靠患者 {n} 名；多图患者 {s['patients_with_ge_2_images']} 名（{multi:.1%}）。",
          f"- A-I 测试患者暴露率：{rate_text}。",f"- A-P 测试患者数：{ap_text}.","",
          "分级规则：少于 3 名患者或 A-P 不能形成三个非空集合为 NOT_FEASIBLE。STRONG 要求多图患者比例至少 25%，且至少两个 A-I seed 暴露率不低于 20%。MODERATE 要求多图患者比例至少 10%，且至少两个 seed 暴露率大于 0%。其余为 WEAK。","",
          f"PATIENT_EXPERIMENT_ENGINEERING_GATE = {gate}。PASS 要求 STRONG 且每个 A-P seed 至少 5 名测试患者；MODERATE/WEAK 为 HOLD，NOT_FEASIBLE 为 FAIL。","",
          "判断只基于患者 ID、图像身份和 split 结构。"]
    (OUT/"reports/smart_split_feasibility.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    return s


def oral_rel(path): return rel(path,"OralTriD")


def group_hash(rows,key="sha256"):
    groups=defaultdict(list)
    for r in rows:
        if r.get(key): groups[r[key]].append(r)
    for h in groups:
        groups[h].sort(key=lambda r:(r.get("canonical_relative_path",oral_rel(r["image_path"])),
                                     r.get("annotation_relative_path",oral_rel(r["annotation_path"]))))
    return groups


def oral_base():
    source, compare=read_csv(ORAL_CSV),read_csv(ORAL_DUP_CSV)
    conflict=[r for r in source if r["cross_label_duplicate"].casefold() == "true"]
    if len({r["image_path"] for r in conflict})!=2 or len(conflict)!=2: raise ValueError("指定跨类别记录缺失或不唯一")
    if len({r["sha256"] for r in conflict})!=1: raise ValueError("指定跨类别文件 SHA-256 不同")
    ev=next((r for r in compare if r["image_sha256"]==conflict[0]["sha256"]),None)
    if not ev or ev["cross_label_duplicate"].casefold()!="true": raise ValueError("A3 exact duplicate 证据未确认")
    base=[]
    for src in source:
        r=dict(src); r["canonical_relative_path"]=oral_rel(r["image_path"]); r["annotation_relative_path"]=oral_rel(r["annotation_path"])
        excluded=src in conflict
        r["base_pool_status"]="EXCLUDED" if excluded else "BASE_POOL_AFTER_CONFLICT_EXCLUSION"
        r["exclusion_reason"]="CROSS_LABEL_EXACT_DUPLICATE_CONFLICT_EXCLUSION" if excluded else ""
        base.append(r)
    write_csv(OUT/"tables/oraltrid_base_pool_after_conflict_exclusion.csv",base,
              list(source[0])+["canonical_relative_path","annotation_relative_path","base_pool_status","exclusion_reason"])
    pool=[r for r in base if r["base_pool_status"]=="BASE_POOL_AFTER_CONFLICT_EXCLUSION"]
    groups=group_hash(pool)
    return pool,{"canonical_records":len(source),"excluded_conflict_records":len(conflict),"base_pool_records":len(pool),
                 "base_pool_unique_sha256":len(groups),"exact_duplicate_groups":sum(len(v)>1 for v in groups.values())}


def oral_assign(rows,seed):
    out=[]
    for row,split in stratified(rows,seed,"class_folder","canonical_relative_path"):
        out.append({**row,"split":split,"split_seed":seed,"image_identity_sha256":row["sha256"],
                    "duplicate_group_id":"oraltrid_sha256_"+row["sha256"] if row["sha256"] else ""})
    return out


def dup_groups(rows):
    return {h:v for h,v in group_hash(rows,"image_identity_sha256").items() if len(v)>1}


def oral_csv_row(r,seed):
    return {"image_path":r["image_path"],"annotation_path":r["annotation_path"],"class_folder":r["class_folder"],
            "image_identity_sha256":r["image_identity_sha256"],"duplicate_group_id":r["duplicate_group_id"],
            "split":r["split"],"split_seed":seed,"canonical_relative_path":r["canonical_relative_path"]}


def freeze_reference(pool,br):
    groups=group_hash(pool)
    test_hash={r["image_identity_sha256"] for r in br if r["split"]=="test"}
    ref=[]
    for h in sorted(test_hash):
        versions=groups[h]; chosen=versions[0]
        all_versions=[{"image_path":r["image_path"],"annotation_path":r["annotation_path"],
                       "class_folder":r["class_folder"],"canonical_relative_path":r["canonical_relative_path"],
                       "annotation_relative_path":r["annotation_relative_path"]} for r in versions]
        ref.append({"image_identity_sha256":h,"selected_image_path":chosen["image_path"],
                    "selected_annotation_path":chosen["annotation_path"],
                    "all_available_annotation_versions":json.dumps(all_versions,ensure_ascii=False,separators=(",",":")),
                    "selection_rule":"canonical relative image path 升序，同路径时 annotation relative path 升序，固定第一条",
                    "selected_class_folder":chosen["class_folder"],
                    "selected_canonical_relative_path":chosen["canonical_relative_path"]})
    write_csv(OUT/"tables/oraltrid_frozen_test_reference.csv",ref,
              ["image_identity_sha256","selected_image_path","selected_annotation_path","all_available_annotation_versions",
               "selection_rule","selected_class_folder","selected_canonical_relative_path"])
    return ref


def exposure(seed,rows,total):
    out=[]
    for h,values in sorted(dup_groups(rows).items()):
        split_rows={s:[r for r in values if r["split"]==s] for s in SPLITS}
        present=[s for s in SPLITS if split_rows[s]]
        out.append({"split_seed":seed,"duplicate_group_id":"oraltrid_sha256_"+h,"image_sha256":h,
                    "duplicate_filenames":json.dumps(sorted(Path(r["image_path"]).name for r in values),ensure_ascii=False),
                    "duplicate_image_paths":json.dumps(sorted(r["canonical_relative_path"] for r in values),ensure_ascii=False),
                    "duplicate_classes":" | ".join(sorted({r["class_folder"] for r in values})),
                    "exact_duplicate_groups_total":total,"train_records":len(split_rows["train"]),
                    "validation_records":len(split_rows["validation"]),"test_records":len(split_rows["test"]),
                    "split_presence":" | ".join(present),
                    "train_validation":"YES" if split_rows["train"] and split_rows["validation"] else "NO",
                    "train_test":"YES" if split_rows["train"] and split_rows["test"] else "NO",
                    "validation_test":"YES" if split_rows["validation"] and split_rows["test"] else "NO",
                    "cross_three_splits":"YES" if len(present)==3 else "NO",
                    "cross_split_duplicate_group":"YES" if len(present)>1 else "NO"})
    return out


def cross_count(rows):
    return sum(len({r["split"] for r in v})>1 for v in dup_groups(rows).values())


def isolate(rows):
    out=[dict(r) for r in rows]; priority={"train":0,"validation":1,"test":2}
    for values in dup_groups(out).values():
        target=max((r["split"] for r in values),key=lambda x:priority[x])
        for r in values: r["split"]=target
    return out


def dedup_bg(bg,ref,seed):
    out=[]
    for split in ("train","validation"):
        groups=defaultdict(list)
        for r in bg:
            if r["split"]==split: groups[r["image_identity_sha256"]].append(r)
        for values in groups.values():
            out.append(min(values,key=lambda r:(r["canonical_relative_path"],r["annotation_relative_path"])))
    if seed==11:
        refs={r["image_identity_sha256"]:r for r in ref}
        test_ids={r["image_identity_sha256"] for r in bg if r["split"]=="test"}
        if set(refs)!=test_ids: raise ValueError("B-G seed11 test identities differ from frozen reference")
        for h,rref in refs.items():
            choices=[r for r in bg if r["split"]=="test" and r["image_identity_sha256"]==h
                     and r["image_path"]==rref["selected_image_path"]]
            if not choices: raise ValueError("Frozen reference path absent from B-G test: "+rref["selected_image_path"])
            out.append({**choices[0],"annotation_path":rref["selected_annotation_path"],"split":"test"})
    else:
        groups=defaultdict(list)
        for r in bg:
            if r["split"]=="test": groups[r["image_identity_sha256"]].append(r)
        for values in groups.values():
            out.append(min(values,key=lambda r:(r["canonical_relative_path"],r["annotation_relative_path"])))
    return out


def oral_metrics(rows,total):
    return {"records_by_split":{s:sum(r["split"]==s for r in rows) for s in SPLITS},
            "unique_images_by_split":{s:len({r["image_identity_sha256"] for r in rows if r["split"]==s}) for s in SPLITS},
            "class_distribution":{s:dict(Counter(r["class_folder"] for r in rows if r["split"]==s)) for s in SPLITS},
            "exact_duplicate_groups_in_base_pool":total,"cross_split_duplicate_groups":cross_count(rows)}


def oral_splits(pool,summary):
    br,bg,bd,ex={}, {}, {}, []
    for seed in SEEDS:
        br[seed]=oral_assign(pool,seed); ex+=exposure(seed,br[seed],summary["exact_duplicate_groups"])
        write_csv(OUT/f"tables/splits/oraltrid_br_seed{seed}.csv",[oral_csv_row(r,seed) for r in br[seed]],
                  ["image_path","annotation_path","class_folder","image_identity_sha256","duplicate_group_id","split","split_seed","canonical_relative_path"])
    write_csv(OUT/"tables/oraltrid_duplicate_split_exposure.csv",ex,
              ["split_seed","duplicate_group_id","image_sha256","duplicate_filenames","duplicate_image_paths",
               "duplicate_classes","exact_duplicate_groups_total","train_records","validation_records","test_records",
               "split_presence","train_validation","train_test","validation_test","cross_three_splits","cross_split_duplicate_group"])
    ref=freeze_reference(pool,br[11])
    for seed in SEEDS:
        bg[seed]=isolate(br[seed])
        write_csv(OUT/f"tables/splits/oraltrid_bg_seed{seed}.csv",[oral_csv_row(r,seed) for r in bg[seed]],
                  ["image_path","annotation_path","class_folder","image_identity_sha256","duplicate_group_id","split","split_seed","canonical_relative_path"])
        bd[seed]=dedup_bg(bg[seed],ref,seed)
        write_csv(OUT/f"tables/splits/oraltrid_bd_seed{seed}.csv",[oral_csv_row(r,seed) for r in bd[seed]],
                  ["image_path","annotation_path","class_folder","image_identity_sha256","duplicate_group_id","split","split_seed","canonical_relative_path"])
    protocols={name:{seed:oral_metrics(mapping[seed],summary["exact_duplicate_groups"]) for seed in SEEDS}
               for name,mapping in (("B-R",br),("B-G",bg),("B-D",bd))}
    ids={name:{r["image_identity_sha256"] for r in mapping[11] if r["split"]=="test"}
         for name,mapping in (("B-R",br),("B-G",bg),("B-D",bd))}
    ref_ids={r["image_identity_sha256"] for r in ref}
    ref_ann={r["image_identity_sha256"]:r["selected_annotation_path"] for r in ref}
    same_ann=all(r["annotation_path"]==ref_ann[r["image_identity_sha256"]] for r in bd[11] if r["split"]=="test")
    fair=ids["B-R"]==ids["B-G"]==ids["B-D"]==ref_ids and same_ann
    same_ids={
        "B_R_B_G_same_seed11_test_identity_set":ids["B-R"]==ids["B-G"],
        "B_R_B_D_same_seed11_test_identity_set":ids["B-R"]==ids["B-D"],
        "B_R_matches_frozen_reference":ids["B-R"]==ref_ids,
    }
    exposure_summary={
        str(seed):{
            "train_validation":sum(r["train_validation"]=="YES" for r in ex if int(r["split_seed"])==seed),
            "train_test":sum(r["train_test"]=="YES" for r in ex if int(r["split_seed"])==seed),
            "validation_test":sum(r["validation_test"]=="YES" for r in ex if int(r["split_seed"])==seed),
            "cross_three_splits":sum(r["cross_three_splits"]=="YES" for r in ex if int(r["split_seed"])==seed),
        } for seed in SEEDS
    }
    gate="PASS" if fair and all(protocols[p][s]["cross_split_duplicate_groups"]==0 for p in ("B-G","B-D") for s in SEEDS) else "FAIL"
    return {"pool":summary,"br":br,"bg":bg,"bd":bd,"reference":ref,"protocols":protocols,"exposure":ex,
            "frozen_test_reference_count":len(ref),"same_annotation":same_ann,"fair_status":"PASS" if fair else "FAIL",
            "same_ids":same_ids,"exposure_summary":exposure_summary,"gate":gate}


def write_oral_report(o):
    p=o["protocols"]
    lines=["# OralTriD 三协议数据划分报告","",
           f"BASE_POOL_AFTER_CONFLICT_EXCLUSION：808 条记录中排除 跨类别冲突组的两个记录 两条同 SHA 跨类别记录，不判断标签。起始池 {o['pool']['base_pool_records']} records、{o['pool']['base_pool_unique_sha256']} 个唯一 SHA-256、{o['pool']['exact_duplicate_groups']} 个 exact duplicate groups。",
           "目标比例 60/20/20；各 class folder 使用最大余数法。canonical relative path 相对 OralTriD 数据集目录。","",
           "## B-R 普通记录级划分","",
           "类别内记录级随机分层，不约束 exact duplicate group。测试评价按 SHA-256 图像身份去重，并使用冻结 reference annotation。","",
           "## B-G 重复簇隔离","",
           "以同 seed B-R 为基础。跨集合 duplicate group 全部移动至优先级最高集合：test > validation > train。","",
           "## B-D 去重","",
           "训练和验证每个 SHA-256 group 按 canonical relative path 排序保留第一条。seed 11 测试使用冻结 reference；seed 23/37 各保留本 seed 测试组中的第一条。","",
           f"seed 11 frozen reference：{o['frozen_test_reference_count']} 个图像身份，每个身份一条固定 annotation，参考表保留全部可用版本。","",
           "| 协议 | Seed | Train | Validation | Test | Train unique | Val unique | Test unique | Cross-split groups |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for prot in ("B-R","B-G","B-D"):
        for seed in SEEDS:
            x=p[prot][seed]; n=x["records_by_split"]; u=x["unique_images_by_split"]
            lines.append(f"| {prot} | {seed} | {n['train']} | {n['validation']} | {n['test']} | {u['train']} | {u['validation']} | {u['test']} | {x['cross_split_duplicate_groups']} |")
    lines+=["","类别目录分布（records / unique SHA-256 images）：","",
            "| Protocol | Seed | Split | OBU | OLK | OLP |","|---|---:|---|---:|---:|---:|"]
    for prot,mapping in (("B-R",o["br"]),("B-G",o["bg"]),("B-D",o["bd"])):
        for seed in SEEDS:
            for split in SPLITS:
                chosen=[r for r in mapping[seed] if r["split"]==split]; c=Counter(r["class_folder"] for r in chosen)
                vals=[f"{c.get(cls,0)} / {len({r['image_identity_sha256'] for r in chosen if r['class_folder']==cls})}" for cls in ("OBU","OLK","OLP")]
                lines.append(f"| {prot} | {seed} | {split} | "+" | ".join(vals)+" |")
    lines+=["","## B-R 重复图片暴露","",
            "tables/oraltrid_duplicate_split_exposure.csv 按 seed 列出全部重复组、文件名和每个 split 的记录数。",
            "| Seed | Duplicate groups total | Train/validation | Train/test | Validation/test | Across all three |",
            "|---:|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        x=o["exposure_summary"][str(seed)]
        lines.append(f"| {seed} | {o['pool']['exact_duplicate_groups']} | {x['train_validation']} | {x['train_test']} | {x['validation_test']} | {x['cross_three_splits']} |")
    lines += [
            f"seed 11 B-R 测试记录 {p['B-R'][11]['records_by_split']['test']} 条，去重后 {p['B-R'][11]['unique_images_by_split']['test']} 个图像身份。","",
            "## 公平性核验","",
            f"- B-R / B-G seed11 test identities 相同：{o['same_ids']['B_R_B_G_same_seed11_test_identity_set']}",
            f"- B-R / B-D seed11 test identities 相同：{o['same_ids']['B_R_B_D_same_seed11_test_identity_set']}",
            f"- B-R 与冻结 reference identities 相同：{o['same_ids']['B_R_matches_frozen_reference']}",
            f"- B-D 使用冻结 annotation path：{o['same_annotation']}",
            f"- FAIR_COMPARISON_GATE：{o['fair_status']}",f"- DUPLICATE_EXPERIMENT_ENGINEERING_GATE：{o['gate']}"]
    (OUT/"reports/oraltrid_protocol_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def phashes(path,cosine):
    with Image.open(path) as im:
        gray=im.convert("L").resize((32,32)); arr=np.asarray(gray,dtype=float)
    dct=cosine.T@arr@cosine; low=dct[:8,:8]; median=float(np.median(low[1:,1:])); ph=0
    for value in low.flatten(): ph=(ph<<1)|int(value>median)
    dharr=np.asarray(gray.resize((9,8)),dtype=float); dh=0
    for value in (dharr[:,1:]>dharr[:,:-1]).flatten(): dh=(dh<<1)|int(value)
    return ph,dh


def contact_sheets(near,limit=50):
    folder=OUT/"evidence/cross_dataset_near_duplicate_contact_sheet"; overview=folder/"overview"
    overview.mkdir(parents=True,exist_ok=True); selected=near[:limit]; idx=[]
    for n,r in enumerate(selected,1):
        idx.append({"review_order":n,"smart_image":r["smart_image"],"oraltrid_image":r["oraltrid_image"],
                    "phash_distance":r["phash_distance"],"dhash_distance":r["dhash_distance"],
                    "smart_category":r["smart_category"],"oraltrid_class":r["oraltrid_class"],
                    "review_status":"UNREVIEWED","contact_sheet":f"overview/contact_sheet_{(n-1)//5+1:02d}.jpg"})
    write_csv(folder/"index.csv",idx,["review_order","smart_image","oraltrid_image","phash_distance","dhash_distance",
              "smart_category","oraltrid_class","review_status","contact_sheet"])
    font=ImageFont.load_default()
    for page_no,start in enumerate(range(0,len(selected),5),1):
        page=Image.new("RGB",(1800,1550),"white"); draw=ImageDraw.Draw(page)
        draw.text((20,12),f"SMART-OM / OralTriD near duplicate candidates page {page_no}",fill="black",font=font)
        for j,r in enumerate(selected[start:start+5]):
            top=45+j*300; draw.rectangle((10,top,1790,top+288),outline="#666666")
            draw.text((20,top+7),f"#{start+j+1} pHash={r['phash_distance']} dHash={r['dhash_distance']} {r['smart_category']} => {r['oraltrid_class']}",fill="black",font=font)
            for label,path,x in (("SMART",r["smart_image"],20),("OralTriD",r["oraltrid_image"],910)):
                try:
                    with Image.open(path) as im:
                        thumb=im.convert("RGB"); thumb.thumbnail((850,230),Image.Resampling.LANCZOS); page.paste(thumb,(x,top+34))
                except Exception: draw.text((x,top+60),"image unreadable",fill="red",font=font)
                draw.text((x,top+270),f"{label}: {Path(path).name}",fill="black",font=font)
        page.save(overview/f"contact_sheet_{page_no:02d}.jpg",quality=90)
    return len(selected)


def cross_audit():
    sm,oral=read_csv(SMART_CSV),read_csv(ORAL_CSV); sg=defaultdict(list)
    for r in sm:
        if r["original_sha256"] and r["original_image_path"] and paired(r["pair_status"]): sg[r["original_sha256"]].append(r)
    og=group_hash(oral); sg={h:sorted(v,key=lambda r:(rel(r["original_image_path"],"SMART-OM"),r["original_image_path"])) for h,v in sg.items()}
    common=set(sg)&set(og); exact=[]
    for h in sorted(common):
        a,b=sg[h],og[h]
        exact.append({"smart_image":a[0]["original_image_path"],"oraltrid_image":b[0]["image_path"],"sha256":h,
                      "smart_subject_id":" | ".join(sorted({r["subject_id_normalized"] for r in a if r["subject_id_normalized"]})),
                      "smart_category":" | ".join(sorted({r["top_level_category"] for r in a})),
                      "oraltrid_class":" | ".join(sorted({r["class_folder"] for r in b}))})
    write_csv(OUT/"tables/cross_dataset_exact_duplicates.csv",exact,
              ["smart_image","oraltrid_image","sha256","smart_subject_id","smart_category","oraltrid_class"])
    ix=np.arange(32); cosine=np.cos(np.pi*(ix[:,None]+.5)*ix[None,:]/32); sh,oh,errors={}, {}, []
    for h,rows in sg.items():
        try: sh[h]=phashes(rows[0]["original_image_path"],cosine)
        except Exception as e: errors.append({"dataset":"SMART-OM","path":rows[0]["original_image_path"],"error":type(e).__name__})
    for h,rows in og.items():
        try: oh[h]=phashes(rows[0]["image_path"],cosine)
        except Exception as e: errors.append({"dataset":"OralTriD","path":rows[0]["image_path"],"error":type(e).__name__})
    near=[]
    for hs,(sp,sd) in sh.items():
        for ho,(op,od) in oh.items():
            if hs==ho and hs in common: continue
            pd,dd=(sp^op).bit_count(),(sd^od).bit_count()
            if pd<=6 or dd<=8:
                a,b=sg[hs],og[ho]
                near.append({"smart_image":a[0]["original_image_path"],"oraltrid_image":b[0]["image_path"],
                             "phash_distance":pd,"dhash_distance":dd,
                             "smart_subject_id":" | ".join(sorted({r["subject_id_normalized"] for r in a if r["subject_id_normalized"]})),
                             "smart_category":" | ".join(sorted({r["top_level_category"] for r in a})),
                             "oraltrid_class":" | ".join(sorted({r["class_folder"] for r in b})),
                             "review_status":"UNREVIEWED"})
    near.sort(key=lambda r:(min(r["phash_distance"]/6,r["dhash_distance"]/8),r["phash_distance"]+r["dhash_distance"],
                            rel(r["smart_image"],"SMART-OM"),oral_rel(r["oraltrid_image"])))
    write_csv(OUT/"tables/cross_dataset_near_duplicate_candidates.csv",near,
              ["smart_image","oraltrid_image","phash_distance","dhash_distance","smart_subject_id","smart_category","oraltrid_class","review_status"])
    sheets=contact_sheets(near)
    gate="PASS" if not errors and len(sh)==len(sg) and len(oh)==len(og) else "HOLD"
    return {"smart_unique":len(sg),"oral_unique":len(og),"errors":errors,"exact":exact,"near":near,
            "contact_count":sheets,"identity_gate":gate}


def update_near_index():
    rows=read_csv(ORAL_NEAR_INDEX)
    for r in rows: r["review_status"]="UNREVIEWED"
    fields=list(rows[0]) if rows else ["review_status"]
    if "review_status" not in fields: fields.append("review_status")
    write_csv(ORAL_NEAR_INDEX,rows,fields)
    return len(rows)


def assertions(s,o,c):
    def clean(x):
        r=dict(x)
        if isinstance(r["test_patient_exposure_rate"],float): r["test_patient_exposure_rate"]=round(r["test_patient_exposure_rate"],8)
        return r
    obj={"split_seeds":list(SEEDS),"target_ratios":RATIOS,
         "SMART-OM":{"A-I":{str(k):clean(s["ai"][k]) for k in SEEDS},
                     "A-P":{str(k):clean(s["ap"][k]) for k in SEEDS}},
         "OralTriD":{p:{str(k):{"cross_split_duplicate_groups":o["protocols"][p][k]["cross_split_duplicate_groups"],
                               "records_by_split":o["protocols"][p][k]["records_by_split"],
                               "unique_images_by_split":o["protocols"][p][k]["unique_images_by_split"]} for k in SEEDS}
                     for p in ("B-R","B-G","B-D")},
         "cross_dataset_identity_check":{"exact_duplicate_pairs":len(c["exact"]),"near_duplicate_candidates":len(c["near"]),
                                          "threshold":{"pHash_max":6,"dHash_max":8},"identity_gate":c["identity_gate"]}}
    write_json(OUT/"tables/split_assertions.json",obj)


def annotation_report():
    sm,orows=read_csv(SMART_CSV),read_csv(ORAL_CSV)
    ss=json.loads((A3/"evidence/smart_om_summary.json").read_text(encoding="utf-8"))
    osum=json.loads((A3/"evidence/oraltrid_summary.json").read_text(encoding="utf-8"))
    sc,oc=Counter(r["top_level_category"] for r in sm),Counter(r["class_folder"] for r in orows)
    labels,shapes,polys,smart_region_attrs=Counter(),Counter(),0,Counter()
    for ann_path in sorted({r["lesion_json_path"] for r in sm}):
        document=json.loads(Path(ann_path).read_text(encoding="utf-8-sig"))
        records=document.get("_via_img_metadata",{})
        records=records.values() if isinstance(records,dict) else []
        for record in records:
            for region in smart_regions(record):
                shape=region.get("shape_attributes",{}) or {}
                if str(shape.get("name","")).casefold()=="polygon":
                    attrs=region.get("region_attributes",{}) or {}
                    smart_region_attrs[json.dumps(attrs,ensure_ascii=False,sort_keys=True)] += 1
    for r in orows:
        doc=json.loads(Path(r["annotation_path"]).read_text(encoding="utf-8-sig"))
        for sh in doc.get("shapes",[]):
            kind=str(sh.get("shape_type","UNKNOWN")); shapes[kind]+=1
            if kind.casefold()=="polygon": polys+=1; labels[str(sh.get("label",""))]+=1
    text=["# 标注意义事实与待审问题","",
          "只整理本地文件可证实的结构，不判断两套 foreground 医学含义是否相同，也不裁定标签。需论文或临床定义的问题列入 NEEDS_LITERATURE_REVIEW。","",
          "## SMART-OM","",
          f"- {len(sm)} 条 VIA lesion records；Variation from normal {sc.get('02. Variation from normal',0)}，OPMD {sc.get('03. OPMD',0)}，Oral Cancer {sc.get('04. Oral Cancer',0)}；Normal 没有 lesion JSON。",
          f"- annotation 目录为 04. Lesion annotation，VIA 结构为 _via_img_metadata、regions、shape_attributes；官方逐图描述表为 Descriptors/03. Descriptors_for_lesion_annotation.xlsx。A3 汇总 {ss['shape_type_counts'].get('polygon',0)} 个 polygon、{ss['shape_type_counts'].get('polyline',0)} 个 polyline。",
          f"- Polygon region_attributes 原文计数：{dict(sorted(smart_region_attrs.items()))}。逐图官方 diagnosis 来自独立 descriptor workbook；A3 有 {ss['records_with_official_diagnosis']} 条 record 具备官方 diagnosis。",
          f"- {ss['descriptor_polygon_count_mismatch_records']} 条 record 的 descriptor label cell 数与 polygon 数不同；这是结构差异，不能单独证明 selective annotation 或说明原因。",
          f"- A3 记录 {ss['coordinate_out_of_bounds_records']} 条 record 存在 polygon 越界。","",
          "## OralTriD","",
          f"- {len(orows)} 条图像/LabelMe JSON 配对；OLP {oc.get('OLP',0)}、OLK {oc.get('OLK',0)}、OBU {oc.get('OBU',0)}。",
          f"- LabelMe shape_type=polygon 共 {polys} 个；shape type 计数 {dict(sorted(shapes.items()))}；polygon labels {dict(sorted(labels.items()))}。",
          f"- 非 polygon shapes {osum['non_polygon_shapes']} 个，画布越界 polygon records {osum['polygon_bounds_invalid']} 条。",
          "- 跨类别冲突组的两个记录 的 SHA-256 相同，目录和 polygon labels 分别记录 OLK/OLP。核心池排除两条记录，不选择标签。","",
          "## NEEDS_LITERATURE_REVIEW","",
          "1. SMART-OM 三个顶层类别的定义、范围和研究适格性。",
          "2. SMART-OM polygon 覆盖范围及 descriptor/polygon 数量差异原因。",
          "3. OralTriD OLP、OLK、OBU 定义和 foreground polygon 目标。",
          "4. 两数据集 foreground 的医学语义可比性。","",
          "ANNOTATION_SEMANTICS_GATE = PENDING_C5B。"]
    (OUT/"reports/ANNOTATION_SEMANTICS_NEEDS_REVIEW.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def reports(s,o,c):
    ai_text=", ".join(f"seed {seed} {s['ai'][seed]['test_patient_exposure_rate']:.1%}" for seed in SEEDS)
    report=["# C.5A Pre-Training Gate Report","",
            "## 1. Executive Summary","",
            f"- SMART-OM 结构合格：{s['structurally_eligible_records']} records、{s['unique_eligible_sha256_images']} 个唯一 SHA-256 图像、{s['unique_reliable_patients']} 名可靠患者、多图患者 {s['patients_with_ge_2_images']} 名。",
            f"- SMART A-I test exposure：{ai_text}；信息量 {s['feasibility']}。",
            f"- OralTriD 核心池 {o['pool']['base_pool_records']} records，seed 11 frozen test identities {o['frozen_test_reference_count']}。",
            f"- 跨数据集 exact {len(c['exact'])} 对、near candidates {len(c['near'])} 对。","",
            "本轮只做结构审计、划分空跑、图像身份检查。未训练、未调参、未算 Dice、未作医学诊断或论文结论。","",
            "## 2. SMART-OM Eligible Patient Cohort","",
            f"{s['total_lesion_records']} 条 lesion records，确认配对 {s['confirmed_pair_records']} 条，STRUCTURALLY_ELIGIBLE {s['structurally_eligible_records']} 条。",
            f"合格唯一路径 {s['unique_eligible_image_paths']}，唯一 SHA 图像 {s['unique_eligible_sha256_images']}；可靠患者编号 records {s['eligible_records_with_reliable_subject']}，患者 {s['unique_reliable_patients']}。",
            "逐条资格见 tables/smart_om_experiment_eligibility.csv。诊断字段只供审计，不作预测输入。","",
            "## 3. SMART-OM Multi-Image Patient Distribution","",
            f"每患者唯一 SHA-256 图像数 min={s['image_stats']['min']}，median={fmt(s['image_stats']['median'])}，mean={fmt(s['image_stats']['mean'])}，max={s['image_stats']['max']}。",
            f"1 张 {s['patients_with_1_image']} 人；≥2 张 {s['patients_with_ge_2_images']} 人；≥3 张 {s['patients_with_ge_3_images']} 人；≥5 张 {s['patients_with_ge_5_images']} 人。",
            "患者类别矩阵保留跨类别计数，不归并单类。","",
            "## 4. SMART-OM A-I Split Dry Run","",
            "| Seed | Train | Validation | Test | Test patients | Train/test overlap patients | Exposed test images | Exposure rate |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        x=s["ai"][seed]; n=x["record_count_by_split"]
        report.append(f"| {seed} | {n['train']} | {n['validation']} | {n['test']} | {x['TEST_PATIENT_COUNT']} | {x['TEST_PATIENT_OVERLAP_COUNT']} | {x['test_exposed_image_count']} | {x['test_patient_exposure_rate']:.1%} |")
    report+=["","## 5. SMART-OM A-P Split Dry Run","",
             "| Seed | Train records/patients | Validation records/patients | Test records/patients | Patient overlap train-val/train-test/val-test |",
             "|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        x=s["ap"][seed]; n=x["record_count_by_split"]; p=x["patient_count_by_split"]
        report.append(f"| {seed} | {n['train']}/{p['train']} | {n['validation']}/{p['validation']} | {n['test']}/{p['test']} | {x['train_val_patient_overlap']}/{x['train_test_patient_overlap']}/{x['val_test_patient_overlap']} |")
    report+=["","## 6. Patient Overlap Exposure","",
             "A-I 患者集合交集、测试患者数、测试重叠患者数与 exposure rate 见 tables/split_assertions.json。分母是测试记录，分子是患者也出现在 train 的测试记录。","",
             "## 7. Patient Experiment Feasibility","",
             f"信息量 {s['feasibility']}；PATIENT_EXPERIMENT_ENGINEERING_GATE = {s['patient_gate']}。定量规则见 reports/smart_split_feasibility.md。","",
             "## 8. OralTriD B-R Protocol","",
             f"{o['pool']['base_pool_records']} 条记录按 class folder 随机分层，seeds 11/23/37，目标 60/20/20，不约束 exact duplicate。","",
             "## 9. OralTriD Duplicate Exposure","",
             f"B-R 跨 split duplicate groups：{[o['protocols']['B-R'][seed]['cross_split_duplicate_groups'] for seed in SEEDS]}。实际文件名见 tables/oraltrid_duplicate_split_exposure.csv。","",
             "## 10. OralTriD Frozen Test Reference","",
             f"从 B-R seed 11 冻结 {o['frozen_test_reference_count']} 个 SHA-256 图像身份，按 canonical relative image path 排序固定选择首个 annotation version，并保存所有版本。","",
             "## 11. OralTriD B-G Protocol","",
             f"B-G 跨 split duplicate groups：{[o['protocols']['B-G'][seed]['cross_split_duplicate_groups'] for seed in SEEDS]}；跨 split group 按 test > validation > train 移动。","",
             "## 12. OralTriD B-D Protocol","",
             f"B-D 跨 split duplicate groups：{[o['protocols']['B-D'][seed]['cross_split_duplicate_groups'] for seed in SEEDS]}；train/validation 去重，seed11 test 用 frozen reference。","",
             "## 13. Fair Comparison Verification","",
             f"seed11 测试身份和 annotation reference：{o['fair_status']}；DUPLICATE_EXPERIMENT_ENGINEERING_GATE = {o['gate']}。","",
             "## 14. Cross-Dataset Exact Duplicate Audit","",
             f"SMART-OM {c['smart_unique']} 个 paired SHA-256 和 OralTriD {c['oral_unique']} 个 SHA-256 比较，发现 {len(c['exact'])} 对。0 不表示绝对不存在视觉重叠。","",
             "## 15. Cross-Dataset Near-Duplicate Candidates","",
             f"复用 A2 pHash/dHash，阈值 pHash≤6 或 dHash≤8，无 embedding、无自动删除。候选 {len(c['near'])} 对，contact sheet 覆盖前 {c['contact_count']} 对。",
             f"CROSS_DATASET_IDENTITY_GATE = {c['identity_gate']}；候选 UNREVIEWED，PASS 仅表示筛查完成。","",
             "## 16. Annotation Semantics Facts","",
             "SMART-OM VIA polygon 与 descriptor 分开；OralTriD 使用 LabelMe polygon 与 OLP/OLK/OBU。详见 annotation semantics review。","",
             "## 17. Remaining Human / Literature Review","",
             "- C.5B 审核类别定义、foreground 语义、descriptor/polygon 对应关系及跨数据集可比性。",
             "- OralTriD A3 35 对候选和本轮跨数据集候选保持 UNREVIEWED。",
             "- 未作标签资格和病理解释决定。","",
             "## 18. Gate Status","",
             f"- PATIENT_EXPERIMENT_ENGINEERING_GATE: {s['patient_gate']}",
             f"- DUPLICATE_EXPERIMENT_ENGINEERING_GATE: {o['gate']}",
             f"- CROSS_DATASET_IDENTITY_GATE: {c['identity_gate']}",
             "- ANNOTATION_SEMANTICS_GATE: PENDING_C5B","",
             "C.5A 完成并停止；未启动训练或 C.5B。"]
    (OUT/"reports/C5A_PRETRAINING_GATE_REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")


def docs(s,o,c,near_n):
    state={"project":"C.5A Pre-Training Data Gate Closure","status":"COMPLETE",
           "started_at":"2026-09-23","completed_at":datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "input_roots":["../A2_dataset_audit","../A3_data_canonicalization"],"output_root":".",
           "last_completed_stage":"pretraining_data_gates_and_split_dry_runs","current_stage":None,
           "gates":{"PATIENT_EXPERIMENT_ENGINEERING_GATE":s["patient_gate"],
                    "DUPLICATE_EXPERIMENT_ENGINEERING_GATE":o["gate"],
                    "CROSS_DATASET_IDENTITY_GATE":c["identity_gate"],
                    "ANNOTATION_SEMANTICS_GATE":"PENDING_C5B"},
           "verification":{"smart_eligible_records":s["structurally_eligible_records"],
                           "smart_eligible_unique_sha256":s["unique_eligible_sha256_images"],
                           "smart_reliable_patients":s["unique_reliable_patients"],
                           "smart_multi_image_patients":s["patients_with_ge_2_images"],
                           "oral_base_records":o["pool"]["base_pool_records"],
                           "oral_duplicate_groups":o["pool"]["exact_duplicate_groups"],
                           "cross_dataset_exact_pairs":len(c["exact"]),
                           "cross_dataset_near_candidates":len(c["near"]),
                           "source_files_modified":False},
           "constraints":{"network_used":False,"model_training":False,"gpu_training":False,
                          "hyperparameter_search":False,"model_metrics_computed":False,
                          "medical_label_adjudication":False,"patient_id_inference":False,
                          "near_duplicate_auto_deletion":False}}
    write_json(OUT/"STATE.json",state)
    (OUT/"PLANS.md").write_text(
        "# C.5A 执行计划\n\n- [x] 复用 A3 canonical 清单与 A2/A3 重复证据。\n"
        "- [x] SMART-OM 结构资格、患者类别矩阵及患者多图统计。\n"
        "- [x] SMART-OM A-I/A-P 三个 seed 划分与暴露统计。\n"
        "- [x] OralTriD 冲突排除、B-R/B-G/B-D、冻结参考与公平性核验。\n"
        "- [x] 跨数据集 SHA-256、pHash、dHash 查重及人工复核图册。\n"
        "- [x] 报告、assertions 和阶段状态文档。\n\n完成后停止；未训练模型，不自动进入 C.5B。\n",encoding="utf-8")
    (OUT/"DECISIONS.md").write_text(
        "# C.5A 冻结工程规则\n\n1. 原始图像、annotation、A2/A3 canonical 输入只读；新结果写入 C5A。A3 near-duplicate index 只新增 review_status=UNREVIEWED。\n"
        "2. SMART-OM 患者池要求确认配对、可读、SHA-256 相符、至少一闭合 polygon 可生成非空 mask、官方 subject ID 可靠。越界≤1 px 标记轻微警示；越界>1 px 排除。\n"
        "3. SMART A-I 按类别内图像记录随机分层，不按患者分组；A-P 按可靠 subject ID 分组；seeds=11/23/37，目标 60/20/20。\n"
        "4. OralTriD 排除 跨类别冲突组的两个记录 两条跨类别同 SHA 记录，不裁定标签。\n"
        "5. B-R 不约束 exact group；B-G 以 test > validation > train 隔离；B-D 对 train/validation 每个 group 按 canonical relative path 留第一条。\n"
        "6. OralTriD seed11 冻结测试身份与 annotation；B-G/B-D 不增加 seed11 测试身份。\n"
        "7. near threshold 复用 A2：pHash≤6 或 dHash≤8；仅列候选不自动删除；跨数据集图册最多取距离排序前50对。\n"
        "8. ANNOTATION_SEMANTICS_GATE=PENDING_C5B；不训练、不调参、不算 Dice、不裁决医学标签。\n",encoding="utf-8")
    (OUT/"RUNBOOK.md").write_text(
        "# C.5A 复现手册\n\n在项目根目录运行命令：python3 C5A_pretraining_gate/scripts/build_c5a_gate.py\n\n"
        "依赖 Python、Pillow、NumPy。脚本只读 A2/A3 本地文件，在 C5A 目录写表、报告和 contact sheet；不联网、不启动模型或 GPU。\n"
        "Seeds=11/23/37，目标 60/20/20；SMART A-P 按可核实患者 ID 分组。OralTriD seed11 frozen reference 是核心比较测试身份集。Assertions 位于 tables/split_assertions.json。\n"
        "阶段完成后停止；annotation semantics 留待 C.5B。\n",encoding="utf-8")
    (OUT/"NEEDS_HUMAN.md").write_text(
        "# C.5A 待人工与文献核查\n\n## C.5B 文献审核\n\n"
        "- [ ] SMART-OM Variation from normal、OPMD、Oral Cancer 定义与研究适格性。\n"
        "- [ ] SMART polygon 覆盖范围及 20 条 descriptor/polygon 数量差异原因。\n"
        "- [ ] OralTriD OLP、OLK、OBU 定义及 foreground polygon 含义。\n"
        "- [ ] 两数据集 foreground 的临床语义可比性。\n\n## Near duplicate 人工复核\n\n"
        f"- [ ] A3 {near_n} 对 OralTriD 候选均为 UNREVIEWED。\n"
        f"- [ ] 跨数据集 {len(c['near'])} 对候选均为 UNREVIEWED；contact sheet 覆盖 {c['contact_count']} 对。\n"
        "- [ ] 人工确认前不按感知哈希删除图像。\n\n未判断标签资格或医学含义；本轮未开始训练。\n",encoding="utf-8")


def print_summary(s,o,c):
    print("C.5A COMPLETE")
    print(f"SMART structurally eligible images: {s['unique_eligible_sha256_images']}")
    print(f"SMART reliable patients: {s['unique_reliable_patients']}")
    print(f"SMART multi-image patients: {s['patients_with_ge_2_images']}")
    print("SMART A-I test patient exposure: "+", ".join(f"seed {seed}={s['ai'][seed]['test_patient_exposure_rate']:.1%}" for seed in SEEDS))
    print(f"Patient experiment gate: {s['patient_gate']}")
    for label,prot in (("B-R","B-R"),("B-G","B-G"),("B-D","B-D")):
        print(f"OralTriD {label} cross-split duplicate groups: {o['protocols'][prot][11]['cross_split_duplicate_groups']}")
    print(f"Duplicate experiment gate: {o['gate']}")
    print(f"Cross-dataset exact duplicates: {len(c['exact'])}")
    print(f"Cross-dataset near-duplicate candidates: {len(c['near'])}")
    print(f"Cross-dataset identity gate: {c['identity_gate']}")
    print("Annotation semantics gate: PENDING_C5B")
    print("Final report: reports/C5A_PRETRAINING_GATE_REPORT.md")


def main():
    for path in (OUT/"tables",OUT/"tables/splits",OUT/"reports",OUT/"evidence"):
        path.mkdir(parents=True,exist_ok=True)
    smart_rows,_=build_smart_eligibility()
    smart=write_smart_reports(smart_splits(smart_rows))
    pool,pool_summary=oral_base()
    oral=oral_splits(pool,pool_summary)
    write_oral_report(oral)
    near_n=update_near_index()
    cross=cross_audit()
    assertions(smart,oral,cross)
    annotation_report()
    reports(smart,oral,cross)
    docs(smart,oral,cross,near_n)
    print_summary(smart,oral,cross)


if __name__=="__main__":
    main()
