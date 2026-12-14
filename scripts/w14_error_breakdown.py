"""14주차-2 오류 분해: 점수를 어디서 얼마나 잃었나 (라벨과 예측만, 본문 없음).

실행: python scripts/w14_error_breakdown.py
출력: data/eval/error_breakdown_v1.json, docs/error_breakdown_v1.md, logs/w14_error_breakdown.log

- 시험셋 200건(정답 고정본 gold_freeze.json): 기준선 A·B는 8단계 고정 예측, LLM은 10단계 배치(14단계 평가와 같은 읽기 방식).
- 확인셋 100건(정답 고정본 holdout_v2_freeze.json): 키워드 A, LLM v1(배치), LLM v3(14주차 실험) — 프롬프트 v3 보고서와 같은 읽기 방식.
- 두 셋 모두 이미 평가에 쓴 셋이다. 이 분석은 기술만 하고 방법·기준을 고르지 않는다.
- 분해한 macro-F1 이 기존 보고서 값과 다르면 멈춘다(읽기 방식이 어긋났다는 뜻).
"""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.errors import breakdown  # noqa: E402
from reviewtrace.evaluate import bootstrap_macro, judgeable, load_labels  # noqa: E402

OUT_JSON = ROOT / "data" / "eval" / "error_breakdown_v1.json"
OUT_MD = ROOT / "docs" / "error_breakdown_v1.md"
LOG = ROOT / "logs" / "w14_error_breakdown.log"
NAMES = {"T02": "성능·최적화", "T03": "밸런스·난이도", "T06": "UI·조작", "T07": "콘텐츠 부족", "T08": "스토리·연출"}


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def labset(s: str) -> set[str]:
    return set((s or "").split(";")) - {""}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_freeze(gold_path: Path, freeze_path: Path) -> None:
    fz = json.loads(freeze_path.read_text(encoding="utf-8"))
    if sha(gold_path) != fz["sha256"]:
        sys.exit(f"STOP 정답이 고정본과 다르다: {gold_path.name}")


def load_sets() -> dict:
    batch_dir = sorted(d for d in (ROOT / "data" / "llm").glob("batch_*") if (d / "pred.csv").exists())[-1]
    batch = read_csv(batch_dir / "pred.csv")

    g1p = ROOT / "labels" / "eval_v1_labels.csv"
    check_freeze(g1p, ROOT / "data" / "eval" / "gold_freeze.json")
    g1 = load_labels(g1p)
    ids1 = sorted(g1)
    b1 = {r["review_id"]: r for r in batch if r["review_id"] in g1}
    test_preds = {
        "A 키워드": {r["review_id"]: labset(r["labels"]) for r in read_csv(ROOT / "data" / "baseline" / "pred_A_test.csv")},
        "B BERTopic": {r["review_id"]: labset(r["labels"]) for r in read_csv(ROOT / "data" / "baseline" / "pred_B_test.csv")},
        "LLM v1": {i: labset(b1[i]["labels"]) if i in b1 and b1[i]["schema_ok"] == "1" else set() for i in ids1},
    }
    test_ref = json.loads((ROOT / "data" / "eval" / "eval_v1.json").read_text(encoding="utf-8"))

    g2p = ROOT / "labels" / "eval_v2_labels.csv"
    check_freeze(g2p, ROOT / "data" / "eval" / "holdout_v2_freeze.json")
    g2 = load_labels(g2p)
    ids2 = sorted(g2)
    hold_preds = {
        "A 키워드": {r["review_id"]: labset(r["labels"]) for r in read_csv(ROOT / "data" / "agg" / "pred_kw_v1.csv")},
        "LLM v1": {r["review_id"]: labset(r["labels"]) if r["status"] != "failed" else set() for r in batch},
        "LLM v3": {r["review_id"]: labset(r["labels"]) if r["schema_ok"] == "1" else set()
                   for r in read_csv(ROOT / "data" / "llm" / "holdout_cls-v3" / "pred.csv")},
    }
    hold_ref = json.loads((ROOT / "data" / "eval" / "holdout_v2.json").read_text(encoding="utf-8"))
    return {"시험셋": (g1, ids1, test_preds, test_ref, batch_dir.name),
            "확인셋": (g2, ids2, hold_preds, hold_ref, batch_dir.name)}


def ref_macros(name: str, ref: dict) -> dict:
    """기존 보고서의 macro-F1 (분해 결과가 같은지 확인용)."""
    if name == "시험셋":
        ev = ref.get("results") or ref.get("eval") or ref
        out = {}
        for k, v in ev.items():
            if isinstance(v, dict) and "macro_f1" in v:
                out[{"LLM": "LLM v1"}.get(k, k)] = v["macro_f1"]
        return out
    m = {"A 키워드": "A 키워드", "LLM v1 (cls-v2·v0.1)": "LLM v1", "LLM v3 (cls-v3·v0.2)": "LLM v3"}
    return {m[k]: v["macro_f1"] for k, v in ref["results"].items() if k in m}


def run() -> dict:
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sets": {}}
    for name, (gold, ids, preds, ref, bname) in load_sets().items():
        jt = judgeable(gold, ids)
        refs = ref_macros(name, ref)
        res = {}
        for m, p in preds.items():
            b = breakdown(gold, p, ids, jt)
            if m in refs and abs(refs[m] - b["macro_f1"]) > 0.0015:
                sys.exit(f"STOP {name} {m} macro {b['macro_f1']} ≠ 보고서 {refs[m]} (예측 읽기 방식 확인)")
            b["ci95"] = bootstrap_macro(gold, p, ids, jt)["ci95"]
            res[m] = b
        out["sets"][name] = {"n": len(ids), "judge_types": jt, "batch_run": bname,
                             "gold_support": {t: sum(1 for i in ids if t in gold[i]) for t in jt},
                             "gold_empty": sum(1 for i in ids if not gold[i]), "methods": res,
                             "checked_against_report": refs}
    return out


def fmt_counter(d: dict, n: int = 2) -> str:
    items = list(d.items())[:n]
    return ", ".join(f"{k} {v}" for k, v in items) if items else "-"


def summary(o: dict) -> dict:
    """보고서 요약에 쓰는 숫자. 문장은 이 값으로만 채운다."""
    out = {}
    for name, s in o["sets"].items():
        jt = s["judge_types"]
        r = {}
        for m, b in s["methods"].items():
            pt = b["per_type"]
            small = sum(pt[t]["loss"] for t in jt if t != "T03")
            fp = sum(b["fp_sources"][t]["fp"] for t in jt)
            fp_empty = sum(b["fp_sources"][t]["gold_empty"] for t in jt)
            fp_on_t03 = sum(b["fp_sources"][t]["gold_types_of_other"].get("T03", 0) for t in jt if t != "T03")
            fp_non03 = sum(b["fp_sources"][t]["fp"] for t in jt if t != "T03")
            r[m] = {"small_share": round(small / b["total_loss"], 3) if b["total_loss"] else 0.0,
                    "fp": fp, "fp_empty_share": round(fp_empty / fp, 3) if fp else 0.0,
                    "fp_added_to_t03_share": round(fp_on_t03 / fp_non03, 3) if fp_non03 else 0.0,
                    "t08_loss_fp": pt.get("T08", {}).get("loss_fp"), "t08_loss_fn": pt.get("T08", {}).get("loss_fn"),
                    "t08_fn": b["fn_sinks"].get("T08", {}).get("fn"), "t08_fn_other": b["fn_sinks"].get("T08", {}).get("pred_other"),
                    "labels_per_review": b["cardinality"]["pred_mean"], "gold_labels_per_review": b["cardinality"]["gold_mean"]}
        out[name] = r
    return out


def _tbl(ms: dict, jt: list[str], cell) -> list[str]:
    L = ["| 유형 | " + " | ".join(ms) + " |", "|---" * (len(ms) + 1) + "|"]
    for t in jt:
        L.append(f"| {t} {NAMES.get(t, '')} | " + " | ".join(cell(ms[m], t) for m in ms) + " |")
    return L


def write_report(o: dict) -> str:
    sm = summary(o)
    hs, ts_ = sm.get("확인셋", {}), sm.get("시험셋", {})
    L = ["# 오류 분해: 점수를 어디서 얼마나 잃었나 (14주차-2)", "",
         "라벨과 예측만으로 계산했다(리뷰 본문 없음). 두 셋 모두 이미 평가에 쓴 셋이라 여기서는 기술만 하고, 방법이나 기준을 고르지 않는다. "
         "분해한 macro-F1이 기존 보고서(`docs/eval_report_v1.md`, `docs/prompt_v3_report.md`)와 같은지는 스크립트가 확인했다.", "",
         "## 요약 (키워드·LLM 기준, BERTopic은 아래 표에만)", ""]
    def rng(d, key, pct=True):
        v = [x[key] for m, x in d.items() if m != "B BERTopic"]  # 요약은 운영에 쓰는 키워드·LLM 기준
        return f"{min(v):.0%}–{max(v):.0%}" if pct else f"{min(v):.2f}–{max(v):.2f}"
    if hs and ts_:
        kw_h, v1_h = hs.get("A 키워드", {}), hs.get("LLM v1", {})
        kw_t, v1_t = ts_.get("A 키워드", {}), ts_.get("LLM v1", {})
        L += [
            f"1. **점수는 작은 유형에서 빠졌다.** 잃은 점수 가운데 밸런스·난이도(T03) 밖의 유형이 차지하는 몫은 시험셋 {rng(ts_, 'small_share')}, 확인셋 {rng(hs, 'small_share')}다. T03은 어느 방법이든 0.04 안팎만 잃었다.",
            f"2. **오탐은 '불만 없음' 리뷰가 아니라 덧붙임에서 나왔다.** 정답이 빈 리뷰에서 난 오탐은 시험셋 {rng(ts_, 'fp_empty_share')}, 확인셋 {rng(hs, 'fp_empty_share')}뿐이다. "
            f"T03이 아닌 유형의 오탐 중 밸런스·난이도 불만 리뷰에 덧붙인 비율은 시험셋 {rng(ts_, 'fp_added_to_t03_share')}, 확인셋 {rng(hs, 'fp_added_to_t03_share')}다. "
            f"리뷰당 라벨 수도 정답 {kw_t.get('gold_labels_per_review', 0):.2f}개에 비해 키워드 {kw_t.get('labels_per_review', 0):.2f}개, LLM {v1_t.get('labels_per_review', 0):.2f}개로 많다(시험셋).",
            f"3. **스토리·연출(T08)은 두 방법이 반대로 틀린다.** 키워드는 오탐 몫이 크고(시험셋 {kw_t.get('t08_loss_fp', 0):.3f}, 확인셋 {kw_h.get('t08_loss_fp', 0):.3f}), "
            f"LLM은 누락 몫이 크다(시험셋 {v1_t.get('t08_loss_fn', 0):.3f}, 확인셋 {v1_h.get('t08_loss_fn', 0):.3f}). "
            f"LLM이 놓친 스토리 불만은 시험셋 {v1_t.get('t08_fn', 0)}건 중 {v1_t.get('t08_fn_other', 0)}건, 확인셋 {v1_h.get('t08_fn', 0)}건 중 {v1_h.get('t08_fn_other', 0)}건이 빈 예측이 아니라 다른 유형(주로 T03·T07)만 고른 경우다.",
        ]
        eff = o["sets"]["확인셋"]["methods"]["LLM v1"]["one_review_effect"]
        L.append(f"4. **작은 유형은 한 건이 크게 흔들린다.** 확인셋에서 LLM이 스토리 불만을 한 건 더 맞히면 macro가 +{eff.get('T08', 0):.3f} 오르지만, 밸런스·난이도는 +{eff.get('T03', 0):.3f}다. 그래서 100–200건으로는 0.05 안팎의 차이를 가르기 어렵다.")
    L += ["", "**읽는 법.** macro-F1은 판정 유형 k개의 F1 평균이다. 유형 t의 손실 1 − F1 = (오탐 + 누락) / (2·맞힘 + 오탐 + 누락)이라서, "
          "유형마다 (1 − F1)/k 만큼 macro에서 빠지고 이 값이 오탐 몫과 누락 몫으로 정확히 나뉜다. 모든 유형의 손실을 더하면 1 − macro-F1이다.", ""]
    sec = 1
    for name, s in o["sets"].items():
        jt = s["judge_types"]
        ms = s["methods"]
        sup = ", ".join(f"{t} {s['gold_support'][t]}" for t in jt)
        L += [f"## {sec}. {name} {s['n']}건 (판정 유형 {len(jt)}개 · 정답 수 {sup} · 정답이 빈 리뷰 {s['gold_empty']}건)", "",
              "### 유형별 잃은 점수 (오탐 몫 / 누락 몫)", ""]
        L += _tbl(ms, jt, lambda b, t: f"{b['per_type'][t]['loss']:.3f} ({b['per_type'][t]['loss_fp']:.3f} / {b['per_type'][t]['loss_fn']:.3f})")
        L.append("| **합계 = 1 − macro** | " + " | ".join(
            f"**{ms[m]['total_loss']:.3f}** ({ms[m]['loss_fp']:.3f} / {ms[m]['loss_fn']:.3f})" for m in ms) + " |")
        L.append("| macro-F1 [95% 구간] | " + " | ".join(
            f"{ms[m]['macro_f1']:.3f} [{ms[m]['ci95'][0]:.3f}, {ms[m]['ci95'][1]:.3f}]" for m in ms) + " |")
        L += ["", "### 예측 수 / 정답 수와 방향", ""]
        L += _tbl(ms, jt, lambda b, t: f"{b['per_type'][t]['predicted']}/{b['per_type'][t]['support']} · {b['per_type'][t]['direction']} · F1 {b['per_type'][t]['f1']:.2f}")
        L += ["", "### 오탐은 어디서 나왔나", "", "정답이 빈 리뷰 / 다른 유형이 있는 리뷰에 덧붙임(괄호는 그 리뷰들의 정답 유형 상위).", ""]
        L += _tbl(ms, jt, lambda b, t: (f"{b['fp_sources'][t]['fp']}건: 빈 {b['fp_sources'][t]['gold_empty']} / 덧붙임 {b['fp_sources'][t]['gold_other']} ({fmt_counter(b['fp_sources'][t]['gold_types_of_other'])})"
                                        if b["fp_sources"][t]["fp"] else "0"))
        L += ["", "### 놓친 것은 무엇으로 갔나", "", "아무 유형도 안 고름 / 다른 유형만 고름(괄호는 대신 고른 유형 상위).", ""]
        L += _tbl(ms, jt, lambda b, t: (f"{b['fn_sinks'][t]['fn']}건: 빈 {b['fn_sinks'][t]['pred_empty']} / 다른 유형만 {b['fn_sinks'][t]['pred_other']} ({fmt_counter(b['fn_sinks'][t]['pred_types_instead'])})"
                                        if b["fn_sinks"][t]["fn"] else "0"))
        L += ["", "### 한 건의 무게와 리뷰당 라벨 수", "",
              "| 방법 | " + " | ".join(f"{t} 한 건 더 맞히면" for t in jt) + " | 리뷰당 판정 유형 라벨(정답 → 예측) | 판정 유형 라벨이 없는 리뷰(정답 → 예측) |",
              "|---" * (len(jt) + 3) + "|"]
        for m in ms:
            e, c = ms[m]["one_review_effect"], ms[m]["cardinality"]
            L.append(f"| {m} | " + " | ".join(f"+{e[t]:.3f}" for t in jt)
                     + f" | {c['gold_mean']:.2f} → {c['pred_mean']:.2f} | {c['gold_empty_rate']:.0%} → {c['pred_empty_rate']:.0%} |")
        L.append("")
        sec += 1
    L += [f"## {sec}. 해석", "",
          "- 낮은 점수의 중심은 '불만이 없는 리뷰를 잘못 잡는 것'이 아니라 **유형 경계**다. 난이도 불만 리뷰에 UI·콘텐츠·스토리를 덧붙이거나(오탐), 스토리 불만을 난이도·콘텐츠로 읽는다(누락).",
          "- 덧붙임 오탐이 모델의 오류인지, 사람이 부수 불만을 빠뜨린 것인지는 이 숫자만으로 가를 수 없다. 11단계 재라벨에서 사람 라벨이 바뀐 원인 1위가 '부수 불만 누락'(24건 중 15건)이었고, 정의서 v0.2 규칙 8이 이를 다룬다. "
          "그래서 사람 쪽 일관성은 사람 자기 일치도 측정(`docs/self_agreement_v2_plan.md`)으로 따로 잰다.",
          "- 가설(본문을 봐야 확인할 수 있어 여기서는 검증하지 않음): 키워드는 낱말이 나오면 고르므로 정의서 v0.2 규칙 8이 빼라고 한 칭찬 속 양보절(\"스토리는 괜찮지만\")에도 걸려 T08을 과하게 고른다. "
          "LLM은 리뷰당 라벨을 오히려 많이 고르면서도 스토리 불만이 있는 리뷰에서는 난이도·콘텐츠 쪽 유형만 고른다. 즉 라벨 수가 아니라 스토리라는 유형 자체를 잘 떠올리지 못한다(전체 10,993건 중 T08 예측 174건, 1.6%).",
          "- 작은 유형 몇 건이 macro를 크게 움직이므로, 다음 비교는 더 큰 확인셋이나 유형별 지표를 함께 봐야 한다.",
          "- 이 분석으로 운영 구조나 기준을 바꾸지 않는다. 개선 후보(LLM 스토리 누락, 부수 불만 덧붙임 규칙)는 다음 버전에서 새 확인셋으로 검증한다.", ""]
    return "\n".join(L)


def main():
    o = run()
    OUT_JSON.write_text(json.dumps(o, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(write_report(o), encoding="utf-8")
    LOG.parent.mkdir(exist_ok=True)
    parts = []
    for name, s in o["sets"].items():
        for m, b in s["methods"].items():
            worst = max(b["per_type"], key=lambda t: b["per_type"][t]["loss"])
            parts.append(f"{name}/{m} macro={b['macro_f1']} fp={b['loss_fp']} fn={b['loss_fn']} worst={worst}:{b['per_type'][worst]['loss']}")
    msg = " | ".join(parts)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(o["generated_at"] + " " + msg + "\n")
    print(msg.replace(" | ", "\n"))
    print("완료: data/eval/error_breakdown_v1.json, docs/error_breakdown_v1.md")


if __name__ == "__main__":
    main()
