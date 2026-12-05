"""13단계: 사람 충실도 검사 결과를 docs/summary_report.md 3절에 넣는다.  python scripts/step13_check_report.py
입력: labels/citation_check_v1.csv (scripts/citation_check_tool.py). 결과 요약은 data/summary_public/citation_check_v1.json 에도 남긴다.
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = 0.95
FAST = 3.0


def main():
    with (ROOT / "labels" / "citation_check_v1.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    ok = sum(r["verdict"] == "faithful" for r in rows)
    fast = [r for r in rows if float(r["seconds"]) < FAST]
    slow = [r for r in rows if float(r["seconds"]) >= FAST]
    ok_slow = sum(r["verdict"] == "faithful" for r in slow)
    bad = [r for r in rows if r["verdict"] == "unfaithful"]
    res = {"checked": n, "faithful": ok, "rate": round(ok / n, 4) if n else None, "target": TARGET,
           "met": bool(n and ok / n >= TARGET), "planned_sample": 50,
           "fast_under_sec": FAST, "fast_n": len(fast), "fast_faithful": sum(r["verdict"] == "faithful" for r in fast),
           "rate_excluding_fast": round(ok_slow / len(slow), 4) if slow else None,
           "unfaithful": [{"sid": r["sid"], "type": r["type"], "note": r["note"]} for r in bad]}
    (ROOT / "data" / "summary_public" / "citation_check_v1.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    L = ["## 3. 사람 충실도 검사 (R03)", "",
         f"화면에 보일 문장 {n}개 전체를 직접 검사했다(계획은 50개였으나 자동 검증 뒤 남은 문장이 {n}개). "
         "기준: 문장의 내용이 인용한 리뷰에 실제로 있으면 충실, 과장·일반화·리뷰에 없는 내용·유형과 맞지 않는 내용이 하나라도 있으면 불충실.", "",
         "| 지표 | 값 |", "|---|---|",
         f"| 충실 | {ok} / {n} (**{ok / n:.1%}**) |",
         f"| 목표 (95% 이상) | {'달성' if res['met'] else '**미달**'} |",
         f"| {FAST:.0f}초 안에 판정한 문장 | {len(fast)}개 (모두 {'충실' if all(r['verdict'] == 'faithful' for r in fast) else '충실/불충실 섞임'}) |",
         f"| 그 {len(fast)}개를 뺀 충실도 | {ok_slow} / {len(slow)} ({res['rate_excluding_fast']:.1%}) |", "",
         "| 불충실 문장 | 유형 | 메모 |", "|---|---|---|"]
    L += [f"| {r['sid']} | {r['type']} | {r['note'] or '—'} |" for r in bad]
    L += ["", f"{FAST:.0f}초 안에 판정한 {len(fast)}개는 다시 읽지 못했을 수 있어, 실제 충실도는 위 값보다 낮을 수 있다. "
          "불충실 문장은 대부분 요약이 해당 유형에 맞추려고 리뷰에 없는 성격(UI·버그·과금·디자인)을 붙인 경우다. "
          "자동 인용 검증은 구절이 원문에 있는지만 보므로 이런 문장을 걸러 내지 못한다.", ""]
    p = ROOT / "docs" / "summary_report.md"
    s = p.read_text(encoding="utf-8")
    s = re.sub(r"\n## 3\. 사람 충실도 검사.*?(?=\n## |\Z)", "", s, flags=re.S)
    s = s.replace("\n## 2. 범위·유형별 요약", "\n" + "\n".join(L) + "\n## 2. 범위·유형별 요약", 1) if "## 2. 범위·유형별 요약" in s else s + "\n".join(L)
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"충실 {ok}/{n} = {ok / n:.1%} · 빠른 판정 {len(fast)}개 제외 시 {res['rate_excluding_fast']:.1%}")


if __name__ == "__main__":
    main()
