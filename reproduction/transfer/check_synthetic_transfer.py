"""用进程内虚构清单校验 C3 额外划分的配对和隔离规则。"""

from dataclasses import dataclass, replace
from itertools import combinations, product
import unittest


ROLES = ("train", "validation", "test")
IDENTITY_FIELDS = ("patient", "lesion", "image", "parent_image")
SOURCE_PROTOCOLS = {"SMART-OM": "A-P", "OralTriD": "B-D"}


@dataclass(frozen=True)
class Case:
    role: str
    patient: str
    lesion: str
    image: str
    parent_image: str
    reference: str


@dataclass(frozen=True)
class Source:
    dataset: str
    protocol: str
    split: int
    model: str
    training_seed: int
    cases: tuple[Case, ...]


@dataclass(frozen=True)
class Evaluation:
    source: Source
    target: str
    references: tuple[tuple[str, str], ...]


def check_synthetic_pair(within: Evaluation, transfer: Evaluation) -> None:
    sources = (within.source, transfer.source)
    if within.target != transfer.target or within.source.dataset != within.target:
        raise ValueError("Fixed target mismatch")
    if {source.dataset for source in sources} != set(SOURCE_PROTOCOLS):
        raise ValueError("Source pairing mismatch")

    run_keys = {(source.split, source.model, source.training_seed) for source in sources}
    if len(run_keys) != 1:
        raise ValueError("Source fit mismatch")
    split, model, training_seed = run_keys.pop()
    if split not in (23, 37) or model not in ("U-Net", "SegFormer MiT-B0") or training_seed != 101:
        raise ValueError("Unexpected source fit")

    for source in sources:
        if source.protocol != SOURCE_PROTOCOLS[source.dataset]:
            raise ValueError("Source protocol mismatch")
        if {case.role for case in source.cases} != set(ROLES):
            raise ValueError("Missing or unexpected role")
        for case in source.cases:
            if any(not getattr(case, field).strip() for field in IDENTITY_FIELDS):
                raise ValueError("Missing identity")

    # 两库采用共享合成身份空间，跨库与库内一起检查每个划分的角色隔离。
    cases = within.source.cases + transfer.source.cases
    for field in IDENTITY_FIELDS:
        role_values = {
            role: {getattr(case, field) for case in cases if case.role == role}
            for role in ROLES
        }
        for left, right in combinations(ROLES, 2):
            if role_values[left] & role_values[right]:
                raise ValueError(f"Role overlap: {field}")

    target_cases = [case for case in within.source.cases if case.role == "test"]
    references = {case.image: case.reference for case in target_cases}
    if len(references) != len(target_cases) or any(not item.strip() for item in references.values()):
        raise ValueError("Incomplete or repeated target reference")
    for evaluation in (within, transfer):
        mapped = dict(evaluation.references)
        if len(mapped) != len(evaluation.references) or mapped != references:
            raise ValueError("Paired reference coverage mismatch")


def synthetic_pair(split: int = 23, model: str = "U-Net", target: str = "SMART-OM") -> tuple[Evaluation, Evaluation]:
    sources = {}
    for dataset, protocol in SOURCE_PROTOCOLS.items():
        cases = []
        for role in ROLES:
            token = f"synthetic-{dataset}-{role}"
            cases.append(Case(role, token + "-p", token + "-l", token + "-i", token + "-o", token + "-r"))
        sources[dataset] = Source(dataset, protocol, split, model, 101, tuple(cases))
    within_source = sources[target]
    transfer_source = next(source for dataset, source in sources.items() if dataset != target)
    references = tuple((case.image, case.reference) for case in within_source.cases if case.role == "test")
    return Evaluation(within_source, target, references), Evaluation(transfer_source, target, references)


class SyntheticTransferChecks(unittest.TestCase):
    def test_prespecified_matrix(self) -> None:
        evaluated_cells = 0
        for split, model, target in product((23, 37), ("U-Net", "SegFormer MiT-B0"), SOURCE_PROTOCOLS):
            with self.subTest(split=split, model=model, target=target):
                pair = synthetic_pair(split, model, target)
                check_synthetic_pair(*pair)
                evaluated_cells += len(pair)
        self.assertEqual(evaluated_cells, 16)

    def test_cross_dataset_overlap(self) -> None:
        within, transfer = synthetic_pair()
        target_case = within.source.cases[-1]
        for field, dev_index in product(IDENTITY_FIELDS, (0, 1)):
            with self.subTest(field=field, role=ROLES[dev_index]):
                cases = list(transfer.source.cases)
                cases[dev_index] = replace(cases[dev_index], **{field: getattr(target_case, field)})
                changed = replace(transfer, source=replace(transfer.source, cases=tuple(cases)))
                with self.assertRaisesRegex(ValueError, f"Role overlap: {field}"):
                    check_synthetic_pair(within, changed)

    def test_missing_identity(self) -> None:
        within, transfer = synthetic_pair()
        cases = tuple(replace(case, patient="") for case in transfer.source.cases)
        changed = replace(transfer, source=replace(transfer.source, cases=cases))
        with self.assertRaisesRegex(ValueError, "Missing identity"):
            check_synthetic_pair(within, changed)

    def test_mismatched_fit(self) -> None:
        within, transfer = synthetic_pair()
        for changed in (replace(transfer.source, split=37), replace(transfer.source, training_seed=202)):
            with self.assertRaisesRegex(ValueError, "Source fit mismatch"):
                check_synthetic_pair(within, replace(transfer, source=changed))

    def test_bad_target_reference(self) -> None:
        within, transfer = synthetic_pair()
        image, reference = transfer.references[0]
        variants = ((), ((image, reference + "-changed"),), transfer.references + transfer.references)
        for references in variants:
            with self.assertRaisesRegex(ValueError, "Paired reference coverage mismatch"):
                check_synthetic_pair(within, replace(transfer, references=references))


if __name__ == "__main__":
    unittest.main(verbosity=2)
