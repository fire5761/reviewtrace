"""14주차 프롬프트 v3 실험: 프롬프트 구성, 새 확인셋 추출, 판정 규칙."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reviewtrace.h1 import holdout_v3_verdict  # noqa: E402
from reviewtrace.labeling import label_path, load_translations  # noqa: E402
from reviewtrace.prompts import build_prompt  # noqa: E402
from reviewtrace.split import build_holdout  # noqa: E402


def test_cls_v3_uses_guide_v02_rules_and_keeps_v2_frozen():
    cfg = json.loads((ROOT / "config" / "llm_v1.json").read_text(encoding="utf-8"))
    assert build_prompt(ROOT, "cls-v2", "v0.1")["sha256"] == cfg["prompt_sha256"]
    p = build_prompt(ROOT, "cls-v3", "v0.2")
    s = p["system"]
    assert p["guide_version"] == "v0.2" and p["sha256"] != cfg["prompt_sha256"]
    assert "7. 부수 불만도 고른다" in s and "10. 사유 없는 총평은 labels = []" in s
    assert "(v0.2)" not in s and "규칙 1" not in s
    assert "No dash for hours" in s and "능력 해금 순서" in s
    with pytest.raises(ValueError):
        build_prompt(ROOT, "cls-v3", "v0.1")


def row(i, day_ts, lang="english", pt=600):
    return {"recommendationid": str(i), "timestamp_created": day_ts, "language": lang, "playtime_at_review_min": pt}


def test_build_holdout_excludes_and_balances():
    a, b, out_ts = 1760572800, 1762905600, 1757000000  # 2025-10-16, 2025-11-12, 묶음 밖
    rows = [row(i, a) for i in range(120)] + [row(1000 + i, b, "koreana" if i % 10 == 0 else "english") for i in range(90)]
    rows += [row(5000 + i, out_ts) for i in range(30)]
    bundles = {"A": ("2025-10-14", "2025-11-06"), "B": ("2025-11-07", "2025-12-06")}
    exclude = {str(i) for i in range(0, 60)}
    out, s = build_holdout(rows, bundles, exclude, n_each=50)
    ids = [x["review_id"] for x in out]
    assert s["counts"] == {"A": 50, "B": 50} and s["overlap_with_excluded"] == 0 and len(set(ids)) == 100
    assert s["pool_after_exclusion"] == {"A": 60, "B": 90}
    assert not set(ids) & exclude and all(x["split"] == "eval-v2" for x in out)
    assert out == build_holdout(rows, bundles, exclude, n_each=50)[0]  # 시드 고정


def test_holdout_verdict_rules():
    ok = holdout_v3_verdict(0.50, 0.40, 0.40, 10, 6, 1.0)
    assert ok["label"] == "추가 측정(유망)" and all(ok["checks"].values())
    assert holdout_v3_verdict(0.44, 0.40, 0.30, 5, 6, 1.0)["label"] == "보류 유지"   # A 대비 +0.04
    assert holdout_v3_verdict(0.50, 0.40, 0.40, 13, 6, 1.0)["checks"]["t06_over_prediction_ok"] is False
    assert holdout_v3_verdict(0.50, 0.40, 0.40, 3, 0, 1.0)["checks"]["t06_over_prediction_ok"] is True
    assert holdout_v3_verdict(0.50, 0.40, 0.40, 3, 2, 0.98)["label"] == "보류 유지"


def test_holdout_label_path_and_translations(tmp_path):
    assert label_path(ROOT, "holdout").name == "eval_v2_labels.csv"
    d = tmp_path / "data" / "clean"
    d.mkdir(parents=True)
    (d / "translations_ko.jsonl").write_text(json.dumps({"review_id": "1", "ko": "가"}) + "\n", encoding="utf-8")
    (d / "translations_ko_eval_v2.jsonl").write_text(json.dumps({"review_id": "2", "ko": "나", "model": "qwen3:8b"}) + "\n",
                                                     encoding="utf-8")
    assert load_translations(tmp_path) == {"1": "가", "2": "나"}
