"""6·7·11단계 라벨링 공통 로직 (화면은 scripts/label_tool.py).

- 라벨 파일 형식은 유형 정의서 v0.1 4절을 따른다:
  review_id, split, labels("T01;T02", 없으면 빈 값), other_note, uncertain, guide_version, labeled_at, seconds
- 라벨 파일·시간 기록은 labels/ 에 두고 저장소에 올린다. 본문은 data/clean 에서 읽기만 한다 (A8).
- AI는 정답 라벨을 만들지 않는다 (06). 이 모듈은 사람이 고른 라벨을 저장·검사만 한다.
- 영어 리뷰에는 참고용 한국어 번역(AI 번역, data/clean/translations_ko.jsonl, 저장소 제외)을
  원문 아래에 보여 줄 수 있다. 번역을 보였는지는 timing_log.csv 의 translation_shown 열에 남긴다.
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from .collect import read_jsonl

LABEL_FIELDS = ("review_id", "split", "labels", "other_note", "uncertain", "guide_version",
                "labeled_at", "seconds")
SETS = {  # --set 값 → (ID 파일, 라벨 파일의 split 값)
    "dev": ("dev_v1_ids.csv", "dev"),
    "eval": ("eval_v1_ids.csv", "test"),
    "holdout": ("eval_v2_ids.csv", "holdout"),  # 14주차 새 확인셋(프롬프트 v3 실험)
}


def label_path(root: Path, set_name: str, relabel: bool = False) -> Path:
    base = {"dev": "dev_v1", "eval": "eval_v1", "holdout": "eval_v2"}[set_name]
    return root / "labels" / f"{base}_{'relabel' if relabel else 'labels'}.csv"


def load_types(root: Path) -> dict:
    return json.loads((root / "config" / "types.json").read_text(encoding="utf-8"))


def parse_rules(md_text: str, marker: str = "") -> list[str]:
    """정의서 1절의 번호 붙은 규칙 문장. marker 가 있으면 그 표시가 든 규칙만."""
    sec = md_text.split("## 1.", 1)[-1].split("## 2.", 1)[0]
    out = []
    for line in sec.splitlines():
        m = re.match(r"^(\d+)\.\s+(.*)$", line.strip())
        if m and marker in m.group(2):
            out.append(f"{m.group(1)}. " + m.group(2).replace("**", ""))
    return out


def parse_guide(md_text: str) -> dict[str, dict]:
    """유형 정의서 표에서 유형별 정의·포함·경계 문장을 뽑는다 (화면 안내용)."""
    out = {}
    for line in md_text.splitlines():
        m = re.match(r"^\|\s*(T\d{2})\s*\|(.+)\|\s*$", line)
        if m:
            cells = [c.strip() for c in m.group(2).split("|")]
            if len(cells) >= 4:
                out[m.group(1)] = {"name": cells[0], "definition": cells[1],
                                   "include": cells[2], "boundary": cells[3].replace("**", "")}
    return out


def load_translations(root: Path) -> dict[str, str]:
    """참고용 번역. translations_ko.jsonl(6·7단계) 과 translations_ko_*.jsonl(14주차 확인셋, 로컬 qwen3) 을 모두 읽는다."""
    out = {}
    for p in sorted((root / "data" / "clean").glob("translations_ko*.jsonl")):
        out.update({r["review_id"]: r["ko"] for r in read_jsonl(p)})
    return out


def load_items(root: Path, set_name: str, relabel: bool = False) -> list[dict]:
    """라벨할 리뷰 목록. 순서는 시드 고정 무작위(재라벨은 다른 시드로 순서를 바꾼다)."""
    ids_file, split = SETS[set_name]
    with (root / "data" / "splits" / ids_file).open(encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    m = json.loads((root / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    appid = next(g for g in m["games"] if g["role"] == "main")["appid"]
    text = {str(r["recommendationid"]): r["review"]
            for r in read_jsonl(root / "data" / "clean" / f"{appid}_negative_clean.jsonl")}
    missing = [x["review_id"] for x in meta if x["review_id"] not in text]
    if missing:
        raise RuntimeError(f"정제본에 없는 리뷰 ID {len(missing)}건: {missing[:3]}")
    ko = load_translations(root)
    items = [{**x, "split": split, "review": text[x["review_id"]], "ko": ko.get(x["review_id"], "")}
             for x in meta]
    random.Random(7 if relabel else 1).shuffle(items)
    return items


def read_labels(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {r["review_id"]: r for r in csv.DictReader(f)}


def write_labels(path: Path, rows: dict[str, dict], order: list[str]) -> None:
    """항목 순서대로 다시 쓴다. 임시 파일에 쓴 뒤 바꿔 끼워 중간에 꺼져도 파일이 깨지지 않게 한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        w.writeheader()
        for rid in order:
            if rid in rows:
                w.writerow({k: rows[rid].get(k, "") for k in LABEL_FIELDS})
    tmp.replace(path)


def validate(labels: list[str], none_checked: bool, other_note: str, valid_ids: set[str],
             notes: list[str]) -> str | None:
    """사람이 고른 값을 검사한다. 문제가 없으면 None, 있으면 안내 문구."""
    if any(t not in valid_ids for t in labels):
        return "알 수 없는 유형 ID"
    if labels and none_checked:
        return "유형을 골랐으면 '불만 유형 없음'은 끄세요."
    if not labels and not none_checked:
        return "유형을 하나 이상 고르거나 '불만 유형 없음'을 체크하세요."
    if "T10" in labels and other_note not in notes:
        return "기타(T10)를 골랐으면 기타 사유를 고르세요."
    return None


def make_row(item: dict, labels: list[str], other_note: str, uncertain: bool, guide_version: str,
             labeled_at: str, seconds: float) -> dict:
    labels = sorted(set(labels))
    return {"review_id": item["review_id"], "split": item["split"], "labels": ";".join(labels),
            "other_note": other_note if "T10" in labels else "", "uncertain": int(bool(uncertain)),
            "guide_version": guide_version, "labeled_at": labeled_at, "seconds": round(seconds, 1)}


def write_timing_log(root: Path) -> Path:
    """labels/ 의 모든 라벨 파일에서 리뷰별 소요 시간을 모아 timing_log.csv 를 다시 만든다."""
    lab = root / "labels"
    meta = {}
    for ids_file, _ in SETS.values():
        p = root / "data" / "splits" / ids_file
        if p.exists():
            with p.open(encoding="utf-8") as f:
                meta.update({r["review_id"]: r for r in csv.DictReader(f)})
    ko = load_translations(root)
    rows = []
    for p in sorted(lab.glob("*_labels.csv")) + sorted(lab.glob("*_relabel.csv")):
        rnd = "relabel" if p.stem.endswith("relabel") else "first"
        for r in read_labels(p).values():
            mm = meta.get(r["review_id"], {})
            rows.append({"file": p.name, "round": rnd, "split": r["split"], "review_id": r["review_id"],
                         "language": mm.get("language", ""),
                         "translation_shown": int(r["review_id"] in ko), "seconds": r["seconds"],
                         "labeled_at": r["labeled_at"]})
    out = lab / "timing_log.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("file", "round", "split", "review_id", "language", "translation_shown",
                                          "seconds", "labeled_at"))
        w.writeheader()
        w.writerows(rows)
    return out


RECHECK_FIELDS = ("review_id", "chars", "before_labels", "after_labels", "before_note", "after_note",
                  "changed", "recheck_seconds", "rechecked_at")


def recheck_path(label_file: Path, tag: str = "") -> Path:
    """재확인 기록 파일. tag 가 있으면 회차별로 따로 둔다(예: v0.2 정의서 재확인)."""
    return label_file.with_name(f"{label_file.stem}_recheck{'_' + tag if tag else ''}_log.csv")


def read_recheck(path: Path) -> dict[str, dict]:
    return read_labels(path)


def recheck_entry(prev_entry: dict | None, before: dict, after: dict, chars: int, seconds: float,
                  at: str) -> dict:
    """재확인 기록 한 줄. 같은 리뷰를 두 번 고쳐도 before 는 처음 라벨을 유지한다."""
    b_lab = prev_entry["before_labels"] if prev_entry else before["labels"]
    b_note = prev_entry["before_note"] if prev_entry else before["other_note"]
    sec = (float(prev_entry["recheck_seconds"]) if prev_entry else 0.0) + seconds
    return {"review_id": before["review_id"], "chars": chars, "before_labels": b_lab,
            "after_labels": after["labels"], "before_note": b_note, "after_note": after["other_note"],
            "changed": int(b_lab != after["labels"] or b_note != after["other_note"]),
            "recheck_seconds": round(sec, 1), "rechecked_at": at}


def write_recheck(path: Path, rows: dict[str, dict], order: list[str]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RECHECK_FIELDS)
        w.writeheader()
        for rid in order:
            if rid in rows:
                w.writerow({k: rows[rid].get(k, "") for k in RECHECK_FIELDS})
    tmp.replace(path)
