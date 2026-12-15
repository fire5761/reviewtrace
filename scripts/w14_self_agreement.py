"""14주차-2: 사람 자기 일치도 (확인셋 100건, 정의서 v0.2).

계획서 목표(macro-F1 0.75)가 이 라벨로 도달 가능한 수준인지 확인한다. 점수를 올리는 실험이 아니다.
기준은 재라벨 전에 docs/self_agreement_v2_plan.md · config/self_agreement_v2.json 에 고정했다.

순서:
  1) python scripts/label_tool.py --set holdout --relabel   # 첫 라벨을 보지 않고 다시 라벨 → labels/eval_v2_relabel.csv
  2) python scripts/w14_self_agreement.py                   # 채점 → data/eval/self_agreement_v2.json, docs/self_agreement_v2_report.md

- 첫 라벨은 holdout_v2_freeze.json 의 해시와 같아야 한다. 다르면 멈춘다(첫 라벨을 고치지 않는다).
- 재라벨은 100건 모두, 기준 고정 시각 이후에, 같은 정의서 버전으로 저장되어 있어야 한다.
- 두 라벨 중 어느 쪽을 정답으로 두어도 유형별 F1 은 같다(FP와 FN이 서로 바뀔 뿐).
- 저장소에는 리뷰 ID와 유형 코드만 쓴다. 본문은 읽지 않는다.
"""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.agreement import ceiling_verdict, compare, timing, unstable_types  # noqa: E402
from reviewtrace.evaluate import bootstrap_macro, evaluate  # noqa: E402

CFG = json.loads((ROOT / "config" / "self_agreement_v2.json").read_text(encoding="utf-8"))
OUT_JSON = ROOT / "data" / "eval" / "self_agreement_v2.json"
OUT_MD = ROOT / "docs" / "self_agreement_v2_report.md"
LOG = ROOT / "logs" / "w14_self_agreement.log"
PLANNED_GAP_H = 36  # 계획: 12.16 오전 재라벨, 첫 라벨(12.14 밤) 뒤 약 36시간 (docs/self_agreement_v2_plan.md 2절)


def rows(p: Path) -> dict[str, dict]:
    with p.open(encoding="utf-8", newline="") as f:
        return {r["review_id"]: r for r in csv.DictReader(f)}


def sets(rs: dict[str, dict]) -> dict[str, set[str]]:
    return {i: set(r["labels"].split(";")) - {""} for i, r in rs.items()}


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def check_inputs(first: dict, relabel: dict, cfg: dict, first_path: Path, freeze_path: Path) -> list[str]:
    """채점 전에 막아야 할 조건. 문제가 없으면 빈 목록."""
    errs = []
    fz = json.loads(freeze_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(first_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if sha != fz["sha256"]:
        errs.append(f"첫 라벨이 고정본과 다르다 (고정 {fz['sha256'][:12]}, 현재 {sha[:12]}) → 이 측정은 무효")
    missing = sorted(set(first) - set(relabel))
    if missing:
        errs.append(f"재라벨이 끝나지 않았다: {len(relabel)}/{len(first)}건")
    extra = sorted(set(relabel) - set(first))
    if extra:
        errs.append(f"확인셋에 없는 리뷰 ID {len(extra)}건")
    fixed = ts(cfg["plan_fixed_at"])
    early = [i for i, r in relabel.items() if ts(r["labeled_at"]) < fixed]
    if early:
        errs.append(f"기준 고정({cfg['plan_fixed_at']}) 전에 저장된 재라벨 {len(early)}건")
    gv = {r["guide_version"] for r in relabel.values()}
    if gv - {cfg["guide_version"]}:
        errs.append(f"재라벨 정의서 버전이 다르다: {sorted(gv)}")
    return errs


def per_f1(ev: dict, jt: list[str]) -> dict[str, float]:
    return {t: ev["per_type"][t]["f1"] for t in jt}


def score(first_rows: dict, relabel_rows: dict, cfg: dict, holdout: dict, dev_ref: dict | None) -> dict:
    jt = cfg["judge_types"]
    g, p = sets(first_rows), sets(relabel_rows)
    ids = sorted(g)
    ev = evaluate(g, p, ids, jt)
    bs = bootstrap_macro(g, p, ids, jt, n=cfg["n_boot"], seed=cfg["seed"])
    s = ev["macro_f1"]
    gap_h = (median(ts(r["labeled_at"]).timestamp() for r in relabel_rows.values())
             - median(ts(r["labeled_at"]).timestamp() for r in first_rows.values())) / 3600
    methods = {}
    for k, v in holdout.get("results", {}).items():
        methods[k] = {"macro_f1": v["macro_f1"], "ratio_to_self": round(v["macro_f1"] / s, 3) if s else None,
                      "per_type": {t: v["per_type"][t]["f1"] for t in jt}}
    sf = per_f1(ev, jt)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "plan": cfg["plan"], "plan_fixed_at": cfg["plan_fixed_at"], "n": len(ids), "judge_types": jt,
        "self_macro_f1": s, "ci95": bs["ci95"], "n_boot": bs["n_boot"], "seed": bs["seed"],
        "exact_match": ev["exact_match"], "per_type_f1": sf,
        "per_type_counts": {t: {"first": ev["per_type"][t]["support"], "relabel": ev["per_type"][t]["predicted"],
                                "both": ev["per_type"][t]["tp"]} for t in jt},
        "agreement": {k: v for k, v in compare(first_rows, relabel_rows).items() if k != "disagreements"},
        "disagreements": compare(first_rows, relabel_rows)["disagreements"],
        "timing": timing(first_rows, relabel_rows), "gap_hours_median": round(gap_h, 1),
        "target": cfg["target"], "unstable": cfg["unstable"],
        "verdict": ceiling_verdict(s, cfg["target"], cfg["unstable"]),
        "unstable_types": unstable_types(sf, cfg["unstable"]),
        "methods_on_same_holdout": methods,
        "reference_dev_v01": dev_ref,
    }


def dev_reference(cfg: dict) -> dict | None:
    r = cfg.get("reference_dev_v01")
    if not r:
        return None
    a, b = rows(ROOT / r["first"]), rows(ROOT / r["relabel"])
    jt = cfg["judge_types"]
    ev = evaluate(sets(a), sets(b), sorted(a), jt)
    return {"n": len(a), "guide_version": "v0.1", "macro_f1": ev["macro_f1"], "per_type_f1": per_f1(ev, jt),
            "exact_match": ev["exact_match"], "note": "11단계 개발셋, 첫 라벨 8.1일 뒤 재라벨. 작은 유형 지지도 2–7건"}


NAMES = {"T03": "밸런스·난이도", "T06": "UI·조작", "T07": "콘텐츠 부족", "T08": "스토리·연출"}


def write_report(o: dict) -> str:
    jt = o["judge_types"]
    v = o["verdict"]
    lines = [
        "# 사람 자기 일치도 (14주차-2, 확인셋 100건 · 정의서 v0.2)", "",
        f"**판정: {v['label']}** — 사람 자기 일치 macro-F1 {o['self_macro_f1']:.3f} "
        f"[95% {o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}], 계획서 목표 {o['target']:.2f}. {v['meaning']}.", "",
        "## 1. 무엇을 쟀나", "",
        f"- 기준(재라벨 전 고정): `{o['plan']}`, 고정 시각 {o['plan_fixed_at']}",
        f"- 확인셋 {o['n']}건을 첫 라벨을 보지 않고 정의서 v0.2로 다시 라벨했다. 첫 라벨과 재라벨 사이 간격(중앙값) {o['gap_hours_median']}시간.",
        "- 첫 라벨을 정답, 재라벨을 예측으로 보고 모델과 같은 함수로 채점했다(어느 쪽을 정답으로 두어도 F1은 같다).",
        f"- 판정 유형: {', '.join(jt)} (확인셋 평가와 같다). 구간은 리뷰 단위 부트스트랩 {o['n_boot']}회.", "",
        "## 2. 결과", "",
        "| 항목 | 값 |", "|---|---|",
        f"| 사람 자기 일치 macro-F1 | **{o['self_macro_f1']:.3f}** [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}] |",
        f"| 완전 일치(모든 유형이 같음) | {o['exact_match']:.0%} |",
        f"| 전 유형 합친 κ | {o['agreement']['pooled_kappa']} |",
        f"| 재라벨 시간 | 합계 {o['timing']['relabel_total'] / 60:.1f}분, 중앙값 {o['timing']['relabel_median']}초 (첫 라벨 중앙값 {o['timing']['first_median']}초) |",
    ]
    if o.get("reference_dev_v01"):
        d = o["reference_dev_v01"]
        lines.append(f"| 참고: 개발셋 v0.1 자기 일치(11단계) | {d['macro_f1']:.3f} ({d['n']}건, 8.1일 간격) |")
    lines += ["", "## 3. 유형별: 사람 자기 일치와 같은 확인셋의 방법별 F1", "",
              "| 유형 | 첫 라벨 | 재라벨 | 둘 다 | 사람 자기 일치 F1 | κ | 키워드 A | LLM v1 | LLM v3 |",
              "|---|---|---|---|---|---|---|---|---|"]
    m = o["methods_on_same_holdout"]
    keys = list(m)
    for t in jt:
        c = o["per_type_counts"][t]
        k = o["agreement"]["per_type"][t]["kappa"]
        k = "-" if k is None else f"{k:.2f}"
        cells = " | ".join(f"{m[x]['per_type'][t]:.2f}" for x in keys)
        lines.append(f"| {t} {NAMES.get(t, '')} | {c['first']} | {c['relabel']} | {c['both']} | "
                     f"**{o['per_type_f1'][t]:.2f}** | {k} | {cells} |")
    lines += ["", f"경계 불안정 유형(자기 일치 F1 < {o['unstable']}): {', '.join(o['unstable_types']) or '없음'}", "",
              "## 4. 목표와 방법을 사람 자기 일치에 대어 보기", "",
              "| 기준·방법 | macro-F1 | 사람 자기 일치 대비 |", "|---|---|---|",
              f"| 계획서 목표 | {o['target']:.3f} | {o['target'] / o['self_macro_f1']:.0%} |" if o['self_macro_f1'] else "",
              f"| 사람 자기 일치 | {o['self_macro_f1']:.3f} | 100% |"]
    for x in keys:
        lines.append(f"| {x} | {m[x]['macro_f1']:.3f} | {m[x]['ratio_to_self']:.0%} |")
    kw = next((x for x in keys if "키워드" in x), None)
    if kw:
        S = o["self_macro_f1"]
        lines += ["", "**간격 나누기 (목표 → 사람 → 방법).** "
                  f"① 목표 − 사람 자기 일치 = {o['target'] - S:+.3f}: 라벨 일관성 쪽 몫(음수면 목표가 사람 일치도 아래). "
                  f"② 사람 자기 일치 − 키워드 = {S - m[kw]['macro_f1']:+.3f}: 방법 쪽 몫. "
                  "②가 어디서 생기는지는 `docs/error_breakdown_v1.md`(유형별 오탐·누락 분해)에 있다."]
    lines += ["", "## 5. 해석 (기준은 재라벨 전에 고정)", "",
              f"- 0.75 이상 → 목표 유지 / 0.60 이상 0.75 미만 → 목표 재설정 / 0.60 미만 → 정의서 정리 먼저. 이번 값 {o['self_macro_f1']:.3f} → **{v['label']}**.",
              "- 이 값은 상한으로 읽는다. 0.75 이상이어도 '도달 가능'이 아니라 '목표를 낮출 근거가 없다'는 뜻이다.",
              "- 개발셋 v0.1 값(11단계)과의 차이에는 정의서 버전(v0.1→v0.2)과 간격(8.1일→이번 간격)이 섞여 있어, 정의서 개정 효과만으로 읽지 않는다.",
              *(["", f"**계획과 다른 점.** 재라벨을 계획(12.16 오전, 첫 라벨 뒤 약 {PLANNED_GAP_H}시간)보다 이르게 했다"
                  f"(간격 중앙값 {o['gap_hours_median']}시간). 기억 효과가 더 클 수 있어 이번 값은 더 느슨한 상한이다. "
                  "그래서 0.75 미만이면 목표가 라벨 일관성보다 높게 잡혔다는 근거가 오히려 강해지고, 0.75 이상이면 목표를 낮출 근거가 없다는 뜻일 뿐이다. "
                  "판정 기준과 경계값은 바꾸지 않았다.", ""] if o["gap_hours_median"] < PLANNED_GAP_H - 12 else []),
              "- 이번 학기 운영 구조(키워드 잠정 + 사람 검토, LLM은 참고)는 이 결과로 바꾸지 않는다.",
              "- 한계: 같은 사람의 일치도이고 간격이 짧아 기억 효과로 높게 나올 수 있다(상한으로 읽는다). "
              "다른 사람과의 일치도는 보통 더 낮다. 100건이라 작은 유형(T06·T08)은 몇 건에 크게 흔들린다.", "",
              f"불일치 {len(o['disagreements'])}건의 리뷰 ID와 두 라벨은 `data/eval/self_agreement_v2.json` 에 있다(본문 없음).", ""]
    return "\n".join(x for x in lines if x is not None)


def main():
    first_path = ROOT / CFG["first_labels"]
    re_path = ROOT / CFG["relabel"]
    if not re_path.exists():
        sys.exit(f"재라벨 파일이 없다: {CFG['relabel']} (먼저 label_tool.py --set holdout --relabel)")
    first, relabel = rows(first_path), rows(re_path)
    errs = check_inputs(first, relabel, CFG, first_path, ROOT / CFG["first_freeze"])
    if errs:
        sys.exit("STOP " + " / ".join(errs))
    holdout = json.loads((ROOT / "data" / "eval" / "holdout_v2.json").read_text(encoding="utf-8"))
    o = score(first, relabel, CFG, holdout, dev_reference(CFG))
    OUT_JSON.write_text(json.dumps(o, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(write_report(o), encoding="utf-8")
    LOG.parent.mkdir(exist_ok=True)
    msg = (f"self n={o['n']} macro={o['self_macro_f1']} ci={o['ci95']} exact={o['exact_match']} "
           f"kappa={o['agreement']['pooled_kappa']} gap_h={o['gap_hours_median']} "
           f"per_type={o['per_type_f1']} verdict={o['verdict']['label']} unstable={o['unstable_types']}")
    with LOG.open("a", encoding="utf-8") as f:
        f.write(o["generated_at"] + " " + msg + "\n")
    print(msg)
    print("완료: data/eval/self_agreement_v2.json, docs/self_agreement_v2_report.md")


if __name__ == "__main__":
    main()
