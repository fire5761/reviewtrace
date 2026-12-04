"""11단계: 개발셋 첫 라벨과 7일 뒤 재라벨의 일치도(κ) 보고서.  python scripts/step11_relabel_report.py

입력: labels/dev_v1_labels.csv (6단계), labels/dev_v1_relabel.csv (label_tool --set dev --relabel)
결과: data/labels/relabel_kappa_v1.json, docs/relabel_report.md, logs/step11.log
판정 규칙은 src/reviewtrace/agreement.py 머리말(재라벨 전에 정함).
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.agreement import KAPPA_MIN, MIN_SUPPORT, compare, timing  # noqa: E402
from reviewtrace.labeling import load_types, read_labels  # noqa: E402


def f(x):
    return "—" if x is None else f"{x:.2f}"


def recheck_section() -> list[str]:
    """정의서 v0.2 개정 뒤 시험셋 재확인 회차(v0.2, v0.2b, …)의 변화와 소요 시간."""
    logs = sorted((ROOT / "labels").glob("eval_v1_labels_recheck_v0.2*_log.csv"))
    if not logs:
        return []
    L = ["## 6. 정의서 v0.2와 시험셋 재확인", "",
         "κ 기준 미만 유형이 넷이라 정의서 v0.2(규칙 8–11)를 만들고 시험셋 200건을 첫 라벨을 띄운 채 다시 확인했다. "
         "읽기 시간 기준은 1초에 50자다(200자 이상 리뷰).", "",
         "| 회차 | 대상 | 바뀐 건수 | 합계 시간 | 200자 이상 중 읽기 시간 충족 |", "|---|---|---|---|---|"]
    for p in logs:
        with p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        long_ = [r for r in rows if int(r["chars"]) >= 200]
        met = sum(float(r["recheck_seconds"]) >= int(r["chars"]) / 50 for r in long_)
        tag = p.stem.replace("eval_v1_labels_recheck_", "").replace("_log", "")
        L.append(f"| {tag} | {len(rows)}건 | {sum(r['changed'] == '1' for r in rows)} | "
                 f"{sum(float(r['recheck_seconds']) for r in rows) / 60:.1f}분 | {met}/{len(long_)} |")
    with (ROOT / "labels" / "eval_v1_labels.csv").open(encoding="utf-8") as f:
        cur = list(csv.DictReader(f))
    from collections import Counter
    c = Counter(t for r in cur for t in r["labels"].split(";") if t)
    L += ["", "현재 시험셋 유형별 건수: " + ", ".join(f"{t} {n}" for t, n in sorted(c.items()))
          + f", 불만 없음 {sum(1 for r in cur if not r['labels'])}", ""]
    rest = ROOT / "labels" / "recheck_v0.2c_ids.txt"
    if rest.exists():
        n = len([x for x in rest.read_text(encoding="utf-8").split() if x])
        L += [f"읽기 시간을 채우지 못한 200자 이상 {n}건(`labels/recheck_v0.2c_ids.txt`)은 14단계 시험셋 평가 전에 다시 본다. "
              "그 전까지 시험셋 정답은 확정이 아니다.", ""]
    return L


def main():
    first = read_labels(ROOT / "labels" / "dev_v1_labels.csv")
    second = read_labels(ROOT / "labels" / "dev_v1_relabel.csv")
    lines = []
    if len(second) < len(first):
        msg = f"STOP 재라벨이 {len(second)}/{len(first)}건이다. 모두 라벨한 뒤 다시 실행한다."
        print(msg)
        (ROOT / "logs" / "step11.log").write_text(msg + "\n", encoding="utf-8", newline="\n")
        return
    names = {t["id"]: t["name"] for t in load_types(ROOT)["types"]}
    r = compare(first, second)
    tm = timing(first, second)
    f_at = max(v["labeled_at"] for v in first.values())
    s_at = min(v["labeled_at"] for v in second.values())
    gap_days = (datetime.fromisoformat(s_at) - datetime.fromisoformat(f_at)).total_seconds() / 86400
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "first_last_labeled_at": f_at, "relabel_first_labeled_at": s_at, "gap_days": round(gap_days, 2),
           "rule": {"kappa_min": KAPPA_MIN, "min_support": MIN_SUPPORT}, "result": r, "timing": tm}
    (ROOT / "data" / "labels").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "labels" / "relabel_kappa_v1.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    below = r["below_threshold_types"]
    L = ["# 개발셋 재라벨 일치도 (11단계)", "",
         f"- 개발셋 {r['n']}건을 6단계 첫 라벨 마지막 저장({f_at[:16]}Z)으로부터 {gap_days:.1f}일 뒤 다시 라벨했다. 첫 라벨은 보지 않았고 순서는 바꿨다(시드 7).",
         f"- 판정 규칙(재라벨 전에 정함): 두 번 중 한 번이라도 {MIN_SUPPORT}건 이상 고른 유형만 κ로 판정한다. κ {KAPPA_MIN} 미만이면 정의서를 고치고 그 유형의 시험셋 라벨을 다시 확인한다(기획서 부록 B 11주차).",
         f"- **판정: {'κ ' + str(KAPPA_MIN) + ' 미만 유형 ' + ', '.join(f'{t} {names[t]}' for t in below) if below else '판정 가능 유형 모두 κ ' + str(KAPPA_MIN) + ' 이상'}**", "",
         "## 1. 전체 일치", "", "| 지표 | 값 |", "|---|---|",
         f"| 리뷰 전체 라벨 완전 일치 | {r['exact_match']:.0%} ({round(r['exact_match'] * r['n'])}/{r['n']}) |",
         f"| 리뷰별 Jaccard 평균 | {r['mean_jaccard']:.2f} |",
         f"| 전 유형 합친 κ (리뷰 × 유형 {r['n'] * 10}칸) | {f(r['pooled_kappa'])} |",
         f"| 기타 사유 일치 (두 번 모두 T10) | {r['other_note_agree']} |",
         f"| 확신 낮음 표시 리뷰 / 그중 불일치 | {r['uncertain_reviews']} / {r['uncertain_disagree']} |", "",
         "## 2. 유형별 κ", "", "| 유형 | 첫 라벨 | 재라벨 | 둘 다 | κ | 95% 구간 | 판정 |", "|---|---|---|---|---|---|---|"]
    for t, v in r["per_type"].items():
        verdict = ("판정 불가(지지도 부족)" if not v["judgeable"] else
                   ("**기준 미만 → 정의서 수정·시험셋 재확인**" if v["below_threshold"] else "기준 이상"))
        ci = f"[{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]" if v["ci95"] else "—"
        L.append(f"| {t} {names[t]} | {v['first']} | {v['relabel']} | {v['both']} | {f(v['kappa'])} | {ci} | {verdict} |")
    L += ["", "50건이라 구간이 넓다. 판정 불가 유형은 일치도를 말할 근거가 없다는 뜻이며, 일치한다는 뜻이 아니다.", "",
          "## 3. 바뀐 리뷰", "", "| 리뷰 ID | 첫 라벨 | 재라벨 | 확신 낮음 (첫/재) |", "|---|---|---|---|"]
    for d in r["disagreements"]:
        L.append(f"| {d['review_id']} | {d['first']} | {d['relabel']} | {'예' if d['uncertain_first'] else '-'} / {'예' if d['uncertain_relabel'] else '-'} |")
    L += ["", "## 4. 직접 분류 시간", "", "| | 첫 라벨 | 재라벨 |", "|---|---|---|",
          f"| 리뷰당 평균 | {tm['first_mean']}초 | {tm['relabel_mean']}초 |",
          f"| 리뷰당 중앙값 | {tm['first_median']}초 | {tm['relabel_median']}초 |",
          f"| 합계 | {tm['first_total']}초 | {tm['relabel_total']}초 |", "",
          "## 5. 한계", "",
          "- 같은 사람이 두 번 라벨한 자기 일치도다. 다른 사람과의 일치도(평가자 간 κ)는 1인 프로젝트라 재지 않았다.",
          "- 두 번 모두 영어 리뷰에 같은 AI 번역을 참고했다. 번역에서 온 해석 차이는 이 일치도에 드러나지 않는다.", ""]
    L += recheck_section()
    (ROOT / "docs" / "relabel_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    log = (f"n={r['n']} gap={gap_days:.1f}d exact={r['exact_match']} pooled_kappa={r['pooled_kappa']} "
           f"below={below} not_judgeable={r['not_judgeable_types']}")
    print(log)
    (ROOT / "logs" / "step11.log").write_text(log + "\n", encoding="utf-8", newline="\n")
    print("완료: docs/relabel_report.md, data/labels/relabel_kappa_v1.json")


if __name__ == "__main__":
    main()
