"""合成匹配及受控暴露的验收用例，不接触项目原图。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE / "scripts"))

from r2_manifest import build_manifest, digest, validate_manifest
from r2_project_inputs import frozen_row, load_project_helpers, near_catalog

ROOT = STAGE.parents[1]
SEED = 261214


def token(label):
    return digest(label)


def row(dataset, identity, version=0, patient=None, site="DT", category="Alpha"):
    image_id = token(("image", identity))
    record_id = f"SYN-{identity}-r{version}"
    return {"record_id": record_id, "image_id": image_id, "reference_id": f"REF-{record_id}",
            "image_path": f"fixture/{identity}.png", "annotation_path": f"fixture/{record_id}.json",
            "record_index": 1 if patient else None, "category": category, "patient_id": patient, "lesion_id": None,
            "width": 640, "height": 640, "diagnosis": category.lower() if patient else None, "site": site if patient else None,
            "file_sha256": token(("bytes", identity)), "pixels_sha256": image_id,
            "annotation_sha256": token(("annotation", record_id)), "mask_sha256": token(("mask", record_id)),
            "foreground_fraction": .031 + .001 * version, "dataset": dataset}


def spec(dataset, experiment, train, val, test, count, **extras):
    return {"experiment": experiment, "dataset": dataset, "data_mode": "SYNTHETIC", "split_id": "primary",
            "matching_seed": SEED, "n_train": train, "n_validation": val, "n_test": test, "n_exposed": count,
            "near_catalog_status": "COMPLETE_FOR_SCOPE", "near_pairs": [], **extras}


def c1_fixture():
    catalog = [row("SMART-OM", f"smart-{i}-{n}", patient=f"SYN-P-{i}", category=f"Group-{i % 6}")
               for i in range(138) for n in range(3 if i < 43 else 2 if i < 95 else 1)]
    unused_photo = row("SMART-OM", "quarantined-0", patient="SYN-QUARANTINED-0")
    unused_neighbor = row("SMART-OM", "quarantined-1", patient="SYN-QUARANTINED-1")
    value = spec("SMART-OM", "C1", 170, 15, 25, 25, min_base_patients=35,
                 catalog=catalog + [unused_photo, unused_neighbor])
    value["near_pairs"] = [{"image_ids": [unused_photo["image_id"], unused_neighbor["image_id"]],
                            "status": "PENDING", "evidence": "synthetic pending adjudication"}]
    return value


def c2_fixture():
    test = [row("OralTriD", f"oral-test-{i}") for i in range(160)]
    validation = [row("OralTriD", f"oral-validation-{i}") for i in range(157)]
    clean = [row("OralTriD", f"oral-train-{i}") for i in range(430)]
    alts = [row("OralTriD", f"oral-test-{i}", 1) for i in range(16)]
    internal = [row("OralTriD", f"oral-train-{i}", 2) for i in range(14)]
    test_ids, val_ids, donors = ([record["record_id"] for record in role] for role in (test, validation, clean))
    return spec("OralTriD", "C2_A", 430, 157, 160, 16, training_reference="different_reference",
                catalog=test + validation + clean + alts + internal, test_record_ids=test_ids,
                validation_record_ids=val_ids, control_pool_record_ids=donors)


def reseal(manifest):
    manifest.pop("manifest_sha256", None)
    manifest["near_catalog_sha256"] = digest(manifest["near_pairs"])
    manifest["manifest_sha256"] = digest(manifest)


def rejects(name, source, cases, mutate, expected, parent=None, reseal_changed=True):
    changed = deepcopy(source)
    mutate(changed)
    if reseal_changed:
        reseal(changed)
    try:
        validate_manifest(changed, parent_manifest=parent)
    except (ValueError, KeyError) as exc:
        if expected not in str(exc):
            raise AssertionError(f"{name}: {exc!s}") from exc
        cases.append({"test": name, "expected": "REJECT", "observed": "REJECT", "rule": str(exc)})
        return
    raise AssertionError(f"{name}: unexpected PASS")


def marker_near(manifest, left, right, status):
    manifest["near_pairs"].append({"image_ids": [left["image_id"], right["image_id"]],
                                   "status": status, "evidence": "synthetic relationship"})


def source_bridge(cases):
    from PIL import Image

    chash, _, _, _, read_mask = load_project_helpers(ROOT)
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        photo = tmp / "photo.png"
        annotation = tmp / "annotation.json"
        Image.new("RGB", (20, 20), (10, 20, 30)).save(photo)
        annotation.write_text(json.dumps({"shapes": [{"shape_type": "polygon", "points": [[1, 1], [6, 1], [6, 6]]}]}))
        from hashlib import sha256
        raw_hash = sha256(photo.read_bytes()).hexdigest()
        payload = {"image_path": str(photo), "annotation_path": str(annotation), "frozen_image_sha256": raw_hash}
        frozen = frozen_row(payload, "OralTriD", chash, read_mask)
        assert frozen["foreground_fraction"] > 0 and frozen["file_sha256"] == raw_hash
        assert frozen["pixels_sha256"] != raw_hash and frozen["annotation_sha256"] != frozen["mask_sha256"]
        witness = tmp / "near.csv"
        witness.write_text("dataset_scope,source_csv_row_a,source_csv_row_b,human_adjudication\nOralTriD,2,3,UNREVIEWED\n")
        links = near_catalog(witness, "OralTriD", {2: "synthetic-A", 3: "synthetic-B"})
        assert links[0]["image_ids"] == ["synthetic-A", "synthetic-B"] and links[0]["status"] == "PENDING"
        cases.append({"test": "synthetic project input hashing and R1 row binding", "expected": "PASS",
                      "observed": "PASS"})


def run():
    results = []
    smart = build_manifest(c1_fixture())
    oral_spec = c2_fixture()
    oral = build_manifest(oral_spec)
    same_spec = spec("OralTriD", "C2_A", 430, 157, 160, 16, training_reference="same_reference")
    same = build_manifest(same_spec, parent=oral)
    weight_spec = spec("OralTriD", "C2_B", 430, 157, 160, 0, n_weighted=14, catalog=oral_spec["catalog"])
    weights = build_manifest(weight_spec, parent=oral)
    duplicate_spec = spec("SMART-OM", "SMART_DUPLICATE", 170, 15, 25, 25)
    duplicate = build_manifest(duplicate_spec, parent=smart)
    for label, item, parent in (("C1 25/15/170", smart, None), ("C2-A 160/157/430", oral, None),
                                ("C2-A same reference derived control reuse", same, oral),
                                ("C2-B 14 upweighted derived control reuse", weights, oral),
                                ("SMART artificial repeats fixed C1 control", duplicate, smart)):
        results.append({"test": label, "expected": "PASS", "observed": "PASS",
                        "details": validate_manifest(item, parent_manifest=parent)})
    assert len(smart["exposure_pairs"]) == 25 and len(smart["arms"]["control"]["train"]) == 170
    assert len(weights["weighted_record_ids"]) == 14 and len(oral["alternative_references"]) == 16
    assert all(row["patient_id"] is None for row in oral["arms"]["control"]["test"])
    assert all(pair["relation"] == "SAME_IMAGE_DIFFERENT_REFERENCE" for pair in oral["exposure_pairs"])
    assert all(pair["relation"] == "SAME_IMAGE_SAME_REFERENCE" for pair in same["exposure_pairs"])
    assert all(row["intervention"] == "ARTIFICIAL_DUPLICATE" for row in duplicate["arms"]["exposed"]["train"][-25:])

    rejects("manifest modification without resealing", smart, results, lambda x: x.update(split_id="tamper"),
            "MANIFEST_SHA256_MISMATCH", reseal_changed=False)
    rejects("C1 validation reference or membership drift", smart, results,
            lambda x: x["arms"]["exposed"].update(validation=list(reversed(x["arms"]["exposed"]["validation"]))), "COMMON_VALIDATION_OR_REFERENCE_DRIFT")
    rejects("C1 missing complete near catalogue", smart, results,
            lambda x: x.update(near_catalog_status="UNVERIFIED"), "NEAR_CATALOG_MISSING")
    rejects("C1 missing patient key", smart, results,
            lambda x: x["arms"]["control"]["validation"][0].update(patient_id=None), "VERIFIED_PATIENT_OR_MATCH_METADATA")
    rejects("C1 unlisted exact pixels", smart, results,
            lambda x: x["arms"]["control"]["train"][0].update(
                pixels_sha256=x["arms"]["control"]["test"][0]["pixels_sha256"]), "IDENTITY_LINK_CONFLICT")
    rejects("C1 unexpected control patient overlap", smart, results,
            lambda x: x["arms"]["control"]["train"][0].update(patient_id=x["arms"]["control"]["test"][0]["patient_id"]),
            "UNLISTED_CROSS_SPLIT_OVERLAP")
    for status in ("PENDING", "VERIFIED_SAME_PHOTO"):
        rejects(f"C1 {status} crossing training test", smart, results, lambda x: marker_near(
            x, x["arms"]["exposed"]["train"][-1], x["arms"]["exposed"]["test"][-1], status),
            "NEAR_DUPLICATE_ACROSS_SPLITS")
    rejects("C2 unvalidated patient mapping", oral, results,
            lambda x: x["arms"]["control"]["train"][0].update(patient_id="manufactured"), "ORALTRID_IDENTITY_MUST_REMAIN_UNKNOWN")
    rejects("C2 unintended validation test relation", oral, results, lambda x: marker_near(
        x, x["arms"]["exposed"]["validation"][0], x["arms"]["exposed"]["test"][0], "PENDING"),
        "NEAR_DUPLICATE_ACROSS_SPLITS")
    rejects("C2 whitelist reference hash mismatch", oral, results,
            lambda x: x["exposure_pairs"][0].update(train_mask_sha256="0" * 64), "ALLOWLIST_BINDING_MISMATCH")
    rejects("C2 wrong matched donor", oral, results, lambda x: x["exposure_pairs"][0].update(
        donor_record_id=x["arms"]["control"]["train"][0]["record_id"]), "SHARED_BASE_OR_MATCH_SLOT_DRIFT")
    rejects("C2 incomplete exposure list", oral, results, lambda x: x["exposure_pairs"].pop(), "EXPOSURE_COUNT_MISMATCH")
    rejects("C2-C unrelated reference image", oral, results, lambda x: x["alternative_references"][0]["records"].append(
        x["arms"]["control"]["validation"][0]), "C2C_ALTERNATIVE_REFERENCE_INVALID")
    rejects("C2-B unplanned sampling weights", weights, results, lambda x: x["arms"]["exposed"]["sampling_weights"].update(
        {x["weighted_record_ids"][0]: 3}), "C2B_INVALID_WEIGHTS_OR_IDENTITY", parent=oral)
    rejects("C2-B changed reference in one arm", weights, results, lambda x: x["arms"]["exposed"].update(train=[
        dict(x["arms"]["exposed"]["train"][0], reference_id="R2-TAMPER"), *x["arms"]["exposed"]["train"][1:]]), "C2B_TRAIN_REFERENCE_OR_ROLE_DRIFT", parent=oral)
    rejects("SMART artificial duplicate lacks provenance", duplicate, results, lambda x: x["arms"]["exposed"]["train"][-1].pop(
        "intervention"), "SAME_REFERENCE_INTERVENTION_BINDING_INVALID", parent=smart)
    rejects("derived manifest wrong parent", same, results, lambda x: x.update(
        parent_manifest_sha256=smart["manifest_sha256"]), "MANIFEST_SHA256_MISMATCH", parent=oral)
    source_bridge(results)

    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        specimen = tmp / "spec.json"
        specimen.write_text(json.dumps(duplicate_spec))
        parent_file = tmp / "parent.json"
        parent_file.write_text(json.dumps(smart))
        output = tmp / "result"
        cli = STAGE / "scripts" / "r2_manifest.py"
        subprocess.run([sys.executable, str(cli), "build", "--spec", str(specimen), "--parent-manifest",
                        str(parent_file), "--output-dir", str(output)], check=True, capture_output=True)
        frozen = output / "manifest.json"
        checked = subprocess.run([sys.executable, str(cli), "check", "--manifest", str(frozen), "--parent-manifest",
                                  str(parent_file), "--expected-sha256", duplicate["manifest_sha256"]],
                                 check=True, capture_output=True, text=True)
        assert json.loads(checked.stdout)["technical_status"] == "PASS"
        results.append({"test": "build/check CLI with pinned parent and manifest hash", "expected": "PASS", "observed": "PASS"})
        bad_pin = subprocess.run([sys.executable, str(cli), "check", "--manifest", str(frozen),
                                  "--expected-sha256", "0" * 64], capture_output=True, text=True)
        assert bad_pin.returncode == 2 and "MANIFEST_SHA256_MISMATCH" in bad_pin.stderr
        results.append({"test": "independent frozen key mismatch", "expected": "REJECT", "observed": "REJECT"})
        real_cli = STAGE / "scripts" / "r2_project_inputs.py"
        for experiment in ("C1", "C2_A"):
            target = tmp / "real" / f"{experiment}.json"
            mode = ["--reference-mode", "different_reference"] if experiment == "C2_A" else []
            result = subprocess.run([sys.executable, str(real_cli), "--experiment", experiment, "--output", str(target), *mode],
                                    capture_output=True, text=True)
            assert result.returncode == 2 and "OPERATION_HOLD" in result.stderr and not target.exists()
            results.append({"test": f"real project input gate before source image read: {experiment}", "expected": "HOLD",
                            "observed": "HOLD"})
    return results


if __name__ == "__main__":
    outcomes = run()
    result = {"data_mode": "SYNTHETIC", "test_status": "PASS", "case_count": len(outcomes), "cases": outcomes}
    print(json.dumps(result, ensure_ascii=False, indent=2))
