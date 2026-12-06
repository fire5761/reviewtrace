"""14단계: 평가 자동화 → 시험셋 1회 → H1 판정 (기획서 R11, 06, 부록 E1).  python scripts/step14_evaluate.py

- 정답: labels/eval_v1_labels.csv (정의서 v0.2 로 확정). 처음 실행할 때 파일 해시를 data/eval/gold_freeze.json 에 고정하고,
  그 뒤 정답 파일이 바뀌면 멈춘다.
- 예측: 기준선 A·B 는 8단계 고정 예측(data/baseline/pred_*_test.csv), LLM 은 10단계 배치(9단계 고정 설정)의 시험셋 리뷰 예측.
  분류실패는 빈 예측으로 센다. 시험셋 정답과 비교한 적 없는 예측이다.
- 시험셋 LLM 평가는 한 번만 한다(data/eval/test_runs.json). 다시 하면 --reuse 로 '재사용'을 기록한다.
- 판정 규칙: src/reviewtrace/h1.py (실행 전 고정).
- 함께 내는 것(R11): 유형별 P/R/F1, 부트스트랩 95% 구간, 검토대기 포함·제외 비교, 묶음별 상위 3 일치, 인용 충실도(13단계 기록).
결과: data/eval/eval_v1.json, docs/eval_report_v1.md, logs/step14.log
"""
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.evaluate import TYPES9, bootstrap_diff, evaluate, judgeable, load_labels  # noqa: E402
from reviewtrace.h1 import top3, verdict  # noqa: E402

GOLD = ROOT / "labels" / "eval_v1_labels.csv"
OUT = ROOT / "data" / "eval"
REF_GOLD = {"v0.1 첫 라벨": "1851bfb", "v0.1 긴 리뷰 재확인 반영": "93df8e4"}
lines = []


def log(m):
    print(m, flush=True)
    lines.append(str(m))
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "step14.log").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_pred(p: Path) -> dict[str, set[str]]:
    with p.open(encoding="utf-8") as f:
        return {r["review_id"]: set((r["labels"] or "").split(";")) - {""} for r in csv.DictReader(f)}


def gold_at(commit: str) -> dict[str, set[str]] | None:
    try:
        txt = subprocess.run(["git", "show", f"{commit}:labels/eval_v1_labels.csv"], cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8", check=True).stdout
    except Exception:  # noqa: BLE001 - git 이 없는 PC 에서는 참고 점수를 건너뛴다
        return None
    return {r["review_id"]: set(r["labels"].split(";")) - {""} for r in csv.DictReader(txt.splitlines())}


def main():
    reuse = "--reuse" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    todo = ROOT / "labels" / "recheck_v0.2c_ids.txt"
    done_log = ROOT / "labels" / "eval_v1_labels_recheck_v0.2c_log.csv"
    if todo.exists() and not (OUT / "gold_freeze.json").exists():
        need = {x for x in todo.read_text(encoding="utf-8").split() if x}
        got = set()
        if done_log.exists():
            with done_log.open(encoding="utf-8") as f:
                got = {r["review_id"] for r in csv.DictReader(f)}
        if need - got:
            log(f"STOP 시험셋 보완 재확인(v0.2c)이 {len(need & got)}/{len(need)}건이다. 끝낸 뒤 정답을 확정한다.")
            return
    freeze = OUT / "gold_freeze.json"
    h = sha(GOLD)
    if freeze.exists():
        fz = json.loads(freeze.read_text(encoding="utf-8"))
        if fz["sha256"] != h:
            log(f"STOP 확정한 정답({fz['sha256'][:12]})과 지금 정답 파일({h[:12]})이 다르다. 정답은 확정 뒤 고치지 않는다.")
            return
    runs_path = OUT / "test_runs.json"
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else []
    if runs and not reuse:
        log(f"STOP 시험셋 LLM 평가는 이미 {len(runs)}번 했다({runs[-1]['at']}). 다시 하려면 --reuse (재사용으로 기록)")
        return
    if not freeze.exists():
        freeze.write_text(json.dumps({"sha256": h, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                      "guide_version": "v0.2"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    gold = load_labels(GOLD)
    ids = sorted(gold)
    split = {}
    with (ROOT / "data" / "splits" / "eval_v1_ids.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split[r["review_id"]] = r["period"]
    bdir = sorted(d for d in (ROOT / "data" / "llm").glob("batch_*") if (d / "pred.csv").exists())[-1]
    with (bdir / "pred.csv").open(encoding="utf-8") as f:
        batch = {r["review_id"]: r for r in csv.DictReader(f) if r["review_id"] in gold}
    missing = [i for i in ids if i not in batch]
    llm = {i: (set(batch[i]["labels"].split(";")) - {""}) if i in batch and batch[i]["schema_ok"] == "1" else set() for i in ids}
    status = {i: batch[i]["status"] if i in batch else "missing" for i in ids}
    preds = {"A 키워드": read_pred(ROOT / "data" / "baseline" / "pred_A_test.csv"),
             "B BERTopic": read_pred(ROOT / "data" / "baseline" / "pred_B_test.csv"), "LLM": llm}
    jt = judgeable(gold, ids)
    ev = {k: evaluate(gold, p, ids, jt) for k, p in preds.items()}
    v = verdict(ev["LLM"]["macro_f1"], ev["B BERTopic"]["macro_f1"])
    diffs = {"LLM − B": bootstrap_diff(gold, llm, preds["B BERTopic"], ids, jt),
             "LLM − A": bootstrap_diff(gold, llm, preds["A 키워드"], ids, jt),
             "A − B": bootstrap_diff(gold, preds["A 키워드"], preds["B BERTopic"], ids, jt)}
    # 검토대기 포함·제외: 자동확정 리뷰와 검토대기 리뷰에서 LLM 이 얼마나 맞는가
    by_status = {}
    for st in ("auto_confirmed", "pending_review", "failed"):
        sub = [i for i in ids if status[i] == st]
        if sub:
            e = evaluate(gold, llm, sub, jt)
            by_status[st] = {"n": len(sub), "exact_match": e["exact_match"], "macro_f1": e["macro_f1"]}
    # 묶음별 상위 3: 정답 집계와 LLM 집계(전체 포함 / 확정 기준만)
    top = {}
    for per in ("A", "B"):
        sub = [i for i in ids if split.get(i) == per]
        g = Counter(t for i in sub for t in gold[i])
        la = Counter(t for i in sub for t in llm[i])
        lc = Counter(t for i in sub if status[i] == "auto_confirmed" for t in llm[i])
        top[per] = {"n": len(sub), "gold": top3(g, TYPES9), "llm_all": top3(la, TYPES9), "llm_confirmed": top3(lc, TYPES9),
                    "gold_counts": dict(sorted(g.items())), "llm_all_counts": dict(sorted(la.items())),
                    "llm_confirmed_counts": dict(sorted(lc.items()))}
    ref = {}
    for name, commit in REF_GOLD.items():
        g = gold_at(commit)
        if g:
            jr = judgeable(g, ids)
            ref[name] = {"judgeable": jr, **{k: evaluate(g, p, ids, jr)["macro_f1"] for k, p in preds.items()}}
    cite = ROOT / "data" / "summary_public" / "citation_check_v1.json"
    citation = json.loads(cite.read_text(encoding="utf-8")) if cite.exists() else None
    runs.append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reuse": bool(runs), "gold_sha256": h})
    runs_path.write_text(json.dumps(runs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    out = {"generated_at": runs[-1]["at"], "gold_sha256": h, "batch_run": bdir.name, "n": len(ids),
           "missing_predictions": missing, "judgeable_types": jt, "verdict": v, "eval": ev, "diffs": diffs,
           "by_status": by_status, "status_counts": dict(Counter(status.values())), "top3": top,
           "reference_gold": ref, "citation_check": citation}
    (OUT / "eval_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_report(out)
    log(f"H1: {v['text']} · LLM {ev['LLM']['macro_f1']:.3f} · A {ev['A 키워드']['macro_f1']:.3f} · B {ev['B BERTopic']['macro_f1']:.3f} "
        f"· 판정 유형 {','.join(jt)}")
    log("완료: data/eval/eval_v1.json, docs/eval_report_v1.md")


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def write_report(o):
    names = {t["id"]: t["name"] for t in json.loads((ROOT / "config" / "types.json").read_text(encoding="utf-8"))["types"]}
    v, ev, d = o["verdict"], o["eval"], o["diffs"]
    L = [f"# 평가 리포트 v1 (14단계): {v['text']}", "",
         f"**판정: LLM macro-F1 {v['llm']:.3f} — 성공선 {v['success_line']:.3f}(0.75 이상이면서 B+0.10), 중단선 {v['stop_line']:.3f}(B+0.05). "
         f"LLM − B = {d['LLM − B']['diff']:+.3f} [95% {d['LLM − B']['ci95'][0]:+.3f}, {d['LLM − B']['ci95'][1]:+.3f}].**", "",
         f"- 시험셋 {o['n']}건(묶음 A·B 각 100) · 정답: 정의서 v0.2 로 확정(sha256 {o['gold_sha256'][:12]}) · 시험셋 LLM 평가 1회",
         f"- 판정 가능 유형(지지도 ≥5): {', '.join(f'{t} {names[t]}' for t in o['judgeable_types'])}. 기타(T10)는 평균에서 뺀다.",
         f"- LLM 예측: 10단계 배치 {o['batch_run'].replace('batch_', '')}(9단계 고정 qwen2.5:7b-instruct · cls-v2 · 정의서 v0.1 프롬프트)의 시험셋 리뷰 예측. 분류실패는 빈 예측.",
         "- 기준선 A·B: 8단계에 고정한 예측을 새 정답으로 다시 채점했다(예측은 그대로).", ""]
    dec = ROOT / "docs" / "eval_decision_v1.md"
    if dec.exists():
        L += [dec.read_text(encoding="utf-8").strip(), ""]
    L += [
         "## 1. 세 방법 비교", "", "| 방법 | macro-F1 | 9개 평균(참고) | 완전 일치 |", "|---|---|---|---|"]
    for k, e in ev.items():
        L.append(f"| {k} | **{e['macro_f1']:.3f}** | {e['macro_f1_all9']:.3f} | {e['exact_match']:.3f} |")
    L += ["", "| 차이 | 값 | 95% 구간 |", "|---|---|---|"]
    L += [f"| {k} | {x['diff']:+.3f} | [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] |" for k, x in d.items()]
    L += ["", "## 2. 유형별 정밀도·재현율·F1", "", "| 유형 | 지지도 | " + " | ".join(f"{k} P/R/F1" for k in ev) + " |",
          "|---|---|" + "---|" * len(ev)]
    for t in TYPES9 + ["T10"]:
        sup = ev["LLM"]["per_type"][t]["support"]
        mark = "" if t in o["judgeable_types"] else " (판정 불가)" if t != "T10" else " (평균 제외)"
        L.append(f"| {t} {names[t]}{mark} | {sup} | " + " | ".join(
            f"{e['per_type'][t]['precision']:.2f}/{e['per_type'][t]['recall']:.2f}/{e['per_type'][t]['f1']:.2f} (예측 {e['per_type'][t]['predicted']})"
            for e in ev.values()) + " |")
    L += ["", "## 3. 검토대기 포함·제외 (LLM)", "", "| 상태 | 리뷰 수 | 완전 일치 | macro-F1 |", "|---|---|---|---|"]
    for st, x in o["by_status"].items():
        L.append(f"| {st} | {x['n']} | {x['exact_match']:.3f} | {x['macro_f1']:.3f} |")
    L += ["", "자동확정이 검토대기보다 정확해야 '확정 기준 집계'가 의미가 있다.", "",
          "## 4. 묶음별 상위 3 (시험셋 100건씩, 건수순)", "", "| 묶음 | 정답 | LLM 전체 포함 | LLM 확정 기준 | 일치(구성) |", "|---|---|---|---|---|"]
    for per, x in o["top3"].items():
        same = "예" if sorted(x["llm_all"]) == sorted(x["gold"]) else "아니오"
        same_c = "예" if sorted(x["llm_confirmed"]) == sorted(x["gold"]) else "아니오"
        L.append(f"| {per} | {', '.join(x['gold'])} | {', '.join(x['llm_all'])} | {', '.join(x['llm_confirmed'])} | 전체 포함 {same} · 확정 {same_c} |")
    L += ["", "시험셋 표본이 묶음당 100건이라 n≥30 규칙 대신 건수순 상위 3으로 비교했다.", ""]
    if o["reference_gold"]:
        L += ["## 5. 참고: 정답 버전에 따른 점수 (판정에 쓰지 않음)", "", "| 정답 | 판정 유형 | " + " | ".join(ev) + " |", "|---|---|" + "---|" * len(ev)]
        for name, r in o["reference_gold"].items():
            L.append(f"| {name} | {','.join(r['judgeable'])} | " + " | ".join(f"{r[k]:.3f}" for k in ev) + " |")
        L.append(f"| v0.2 확정 (판정) | {','.join(o['judgeable_types'])} | " + " | ".join(f"{e['macro_f1']:.3f}" for e in ev.values()) + " |")
        L.append("")
    c = o["citation_check"]
    if c:
        L += ["## 6. 인용 충실도 (13단계 사람 검사)", "",
              f"화면 문장 {c['checked']}개 중 {c['faithful']}개 충실({c['faithful'] / c['checked']:.1%}), 목표 95% {'달성' if c['met'] else '미달'}. "
              f"{c['fast_under_sec']:.0f}초 안에 판정한 {c['fast_n']}개를 빼면 {c['rate_excluding_fast']:.1%}. 계획 표본 {c['planned_sample']}개보다 적다.", ""]
    ab = ROOT / "docs" / "ab_offline_v1.md"
    if ab.exists():
        L += [ab.read_text(encoding="utf-8").strip().replace("## ", "## 7. ", 1).replace("\n## 온라인", "\n## 8. 온라인"), ""]
    L += ["## 9. 한계", "",
          "- 정답은 1인 라벨이고, 개발셋 자기 일치도(κ)가 4개 유형에서 0.6 미만이었다(11단계). 정의서 v0.2로 고쳐 재확인했다.",
          "- LLM 프롬프트는 정의서 v0.1로 만들었고 정답은 v0.2 기준이다. 규칙 8–11(부수 불만·경계·총평)이 프롬프트에 없다.",
          "- 영어 리뷰 라벨에 같은 계열 AI 번역을 참고했다. 기준선 A 사전 초안을 만든 AI 도구가 시험셋 본문을 읽은 적이 있다.",
          "- 시험셋 한국어 리뷰는 9건뿐이라 언어별 결론은 내지 않는다.", ""]
    (ROOT / "docs" / "eval_report_v1.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
