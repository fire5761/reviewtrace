"""14-1단계: A/B 오프라인 비교 + 온라인 배정 시뮬레이션.  python scripts/step14_1_ab.py

① 오프라인 비교 (docs/ab_test_plan.md 2절): 같은 분류 결과로 두 화면 규칙의 결론을 만들고 사람 정답과 비교한다.
   - 화면 A(대조): 전체 포함 집계를 바로 보여 준다(배지 없음).
   - 화면 B(실험): 확정 기준 집계 + 순위 안정성 배지 + 검토 큐.
   - 묶음 규모(568·456건)는 12단계 집계(data/agg/agg_v1.json), 정답은 시험셋(묶음당 100건, data/eval/eval_v1.json)의 건수순 상위 3.
   - 전환 구조(14단계 결정: 키워드 A, 전부 잠정)도 시험셋 규모에서 같은 방식으로 비교한다.
   시험셋 예측은 14단계에서 이미 쓴 것을 다시 집계만 한다(새 평가·새 선택 없음).
② 온라인 배정 시뮬레이션: 가상 계정으로 고정 배정과 SRM 검사, 표본 계산을 확인한다.
결과: data/eval/ab_offline_v1.json, docs/ab_offline_v1.md (평가 리포트에 포함), logs/step14_1.log
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.ab_assign import EXPERIMENT, assign, sample_size, srm_check  # noqa: E402
from reviewtrace.evaluate import TYPES9  # noqa: E402
from reviewtrace.h1 import top3  # noqa: E402


def read_labels(p):
    with p.open(encoding="utf-8") as f:
        return {r["review_id"]: set((r["labels"] or "").split(";")) - {""} for r in csv.DictReader(f)}


def main():
    agg = json.loads((ROOT / "data" / "agg" / "agg_v1.json").read_text(encoding="utf-8"))["results"]
    ev = json.loads((ROOT / "data" / "eval" / "eval_v1.json").read_text(encoding="utf-8"))
    gold = read_labels(ROOT / "labels" / "eval_v1_labels.csv")
    kw = read_labels(ROOT / "data" / "baseline" / "pred_A_test.csv")
    split = {}
    with (ROOT / "data" / "splits" / "eval_v1_ids.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split[r["review_id"]] = r["period"]
    rows = []
    for per, key in (("A", "묶음 A"), ("B", "묶음 B")):
        g = ev["top3"][per]["gold"]
        a = agg[key]
        screen_a = sorted(t for t, _ in a["all_inclusive"]["ranked"][:3])
        screen_b = sorted(t for t, _ in a["confirmed"]["ranked"][:3])
        stable = a["badge"]["stable"]
        sub = [i for i in gold if split.get(i) == per]
        kw_top = top3(Counter(t for i in sub for t in kw[i]), TYPES9)
        rows.append({
            "bundle": per, "gold_top3_test": g,
            "screen_A": {"top3": screen_a, "shows_conclusion": True, "correct": sorted(g) == screen_a},
            "screen_B": {"top3": screen_b, "badge": a["badge"]["label"], "shows_conclusion": stable,
                         "correct": sorted(g) == screen_b,
                         "pending_to_confirm": a["status"].get("pending_review", 0),
                         "review_hours": round(a["status"].get("pending_review", 0) * 24.1 / 3600, 1)},
            "llm_test_all": ev["top3"][per]["llm_all"], "llm_test_confirmed": ev["top3"][per]["llm_confirmed"],
            "keyword_test": kw_top, "keyword_correct": sorted(kw_top) == sorted(g)})
    wrong_a = sum(1 for r in rows if r["screen_A"]["shows_conclusion"] and not r["screen_A"]["correct"])
    wrong_b = sum(1 for r in rows if r["screen_B"]["shows_conclusion"] and not r["screen_B"]["correct"])
    held_b = sum(1 for r in rows if not r["screen_B"]["shows_conclusion"])
    # ② 온라인 배정 시뮬레이션
    n_need = sample_size(0.40, 0.50)
    ids = [f"studio-{k:05d}" for k in range(2 * n_need)]
    arms = Counter(assign(i) for i in ids)
    sticky = all(assign(i) == assign(i) for i in ids[:200])
    srm_ok = srm_check(arms["A"], arms["B"])
    srm_bad = srm_check(int(len(ids) * 0.56), len(ids) - int(len(ids) * 0.56))
    small = Counter(assign(f"studio-{k:05d}") for k in range(20))
    out = {"experiment": EXPERIMENT, "offline": rows, "wrong_conclusion_shown": {"A": wrong_a, "B": wrong_b},
           "held_by_badge_B": held_b,
           "online_sim": {"sample_size_per_arm": n_need, "accounts": len(ids), "arms": dict(arms), "sticky": sticky,
                          "srm": srm_ok, "srm_example_56_44": srm_bad, "small_20": dict(small)}}
    (ROOT / "data" / "eval" / "ab_offline_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                             encoding="utf-8", newline="\n")
    write_md(out)
    msg = f"A 화면 잘못된 결론 {wrong_a}/2 · B 화면 잘못된 결론 {wrong_b}/2 (배지로 보류 {held_b}) · 배정 {dict(arms)} SRM p={srm_ok['p']}"
    print(msg)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "step14_1.log").write_text(msg + "\n", encoding="utf-8", newline="\n")


def j(x):
    return "·".join(x) or "없음"


def write_md(o):
    L = ["## A/B 오프라인 비교 (14-1단계)", "",
         "같은 분류 결과(10단계 LLM 배치)로 두 화면 규칙의 결론을 만들어 사람 정답과 비교했다. 정답 상위 3은 시험셋(묶음당 100건)의 건수순이다. "
         "고정 입력 비교라 사용자 실험 결과로 해석하지 않는다.", "",
         "| 묶음 | 정답 상위 3 | 화면 A: 전체 포함 바로 보기 | 화면 B: 확정 기준 + 배지 | B 결론 보류 비용(검토대기) |", "|---|---|---|---|---|"]
    for r in o["offline"]:
        a, b = r["screen_A"], r["screen_B"]
        L.append(f"| {r['bundle']} | {j(r['gold_top3_test'])} | {j(a['top3'])} → {'맞음' if a['correct'] else '**틀림**'} | "
                 f"{j(b['top3'])}, {b['badge']} → {'결론 보류' if not b['shows_conclusion'] else ('맞음' if b['correct'] else '**틀림**')} | "
                 f"{b['pending_to_confirm']}건 (약 {b['review_hours']}시간) |")
    L += ["", f"- 잘못된 결론을 보여 준 묶음: 화면 A {o['wrong_conclusion_shown']['A']}/2, 화면 B {o['wrong_conclusion_shown']['B']}/2. "
          f"배지가 결론을 보류한 묶음은 {o['held_by_badge_B']}개다.",
          "- 화면 B의 배지는 두 집계(확정 기준·전체 포함)가 서로 같은지만 보므로, 두 집계가 같은 모델 편향(T06·T07 과다, T08 과소)을 함께 가지면 틀린 순위를 '확정'으로 보여 준다. "
          "이번 비교에서 B 규칙은 A 규칙보다 잘못된 결론을 줄이지 못했다.", "",
          "시험셋 규모(묶음당 100건)에서 같은 비교:", "",
          "| 묶음 | 정답 | LLM 전체 포함 | LLM 확정 기준 | 키워드 A (전환 구조) |", "|---|---|---|---|---|"]
    for r in o["offline"]:
        L.append(f"| {r['bundle']} | {j(r['gold_top3_test'])} | {j(r['llm_test_all'])} | {j(r['llm_test_confirmed'])} | "
                 f"{j(r['keyword_test'])} → {'맞음' if r['keyword_correct'] else '틀림'} |")
    s = o["online_sim"]
    L += ["", "키워드 A 결과도 참고일 뿐이며, 전환 구조에서 순위 결론은 사람이 확정한 리뷰로만 낸다(14단계 결정).", "",
          "## 온라인 배정 시뮬레이션 (14-1단계)", "",
          f"- 필요한 표본: 기준 완료율 40%에서 +10%p를 잡으려면(양측 0.05, 검정력 0.8) 버전당 **{s['sample_size_per_arm']}계정**.",
          f"- 가상 계정 {s['accounts']}개를 `hash(account_id + \"{o['experiment']}\") mod 100`으로 배정: A {s['arms']['A']} · B {s['arms']['B']}, "
          f"같은 계정은 다시 배정해도 같은 버전({'확인' if s['sticky'] else '실패'}). SRM 검사 p = {s['srm']['p']} → {'불일치' if s['srm']['srm'] else '문제 없음'}.",
          f"- 배정이 56:44로 치우친 경우의 SRM 검사: p = {s['srm_example_56_44']['p']} → {'불일치로 결과를 쓰지 않음' if s['srm_example_56_44']['srm'] else '문제 없음'}.",
          f"- 계정 20개를 배정한 결과는 A {s['small_20'].get('A', 0)} · B {s['small_20'].get('B', 0)}이다. 이 정도 소수에서는 비율이 크게 흔들릴 수 있다(과제03의 가상 사용자 20명은 13:7). "
          f"실제 실험은 버전당 {s['sample_size_per_arm']}계정이 필요해 학기 중에는 하지 않는다.", ""]
    (ROOT / "docs" / "ab_offline_v1.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
