"""13단계: 인용 요약 사람 충실도 검사 (R03 목표: 화면에 보일 문장 50개 중 48개 이상).

실행: python scripts/citation_check_tool.py
- data/summary/check_sample_v1.json 의 문장 50개를 하나씩 보여 준다. 인용한 리뷰 원문에서 인용 구절은 노란색으로 표시한다.
- 판단 기준: 문장의 내용이 인용한 리뷰에 실제로 있는가. 과장·일반화(일부 리뷰 내용을 '대부분'처럼)·리뷰에 없는 내용이
  하나라도 있으면 '불충실'.
- 단축키: 1 = 충실, 2 = 불충실. 한 건씩 labels/citation_check_v1.csv 에 바로 쓰고, 다시 열면 이어서 한다.
- python scripts/citation_check_tool.py --fast 3 : 3초 안에 판정한 문장만 다시 본다(판정과 시간을 새로 덮어쓴다).
"""
import argparse
import csv
import json
import sys
import time
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import font as tkfont
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "summary" / "check_sample_v1.json"
OUT = ROOT / "labels" / "citation_check_v1.csv"
FIELDS = ["sid", "scope", "type", "verdict", "note", "seconds", "checked_at", "rechecked"]

if not SAMPLE.exists():
    sys.exit("data/summary/check_sample_v1.json 이 없다. scripts/step13_summarize.py 를 먼저 실행한다.")
ap = argparse.ArgumentParser()
ap.add_argument("--fast", type=float, default=0, help="이 초보다 빨리 판정한 문장만 다시 본다")
args = ap.parse_args()
all_items = json.loads(SAMPLE.read_text(encoding="utf-8"))["items"]
done = {}
if OUT.exists():
    with OUT.open(encoding="utf-8") as f:
        done = {r["sid"]: r for r in csv.DictReader(f)}
items = all_items
if args.fast:
    redo = {sid for sid, r in done.items() if float(r["seconds"]) < args.fast}
    items = [x for x in all_items if x["sid"] in redo]
    for sid in redo:
        done[sid] = {**done[sid], "redo_from": done[sid]["verdict"]}
    pending = set(redo)
    if not items:
        sys.exit(f"{args.fast}초 안에 판정한 문장이 없다.")


def write():
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for it in all_items:
            if it["sid"] in done:
                w.writerow({k: done[it["sid"]].get(k, "") for k in FIELDS})
    tmp.replace(OUT)


class App:
    def __init__(self, root):
        self.root = root
        root.title("ReviewTrace 인용 충실도 검사 (R03)")
        root.geometry("1200x860")
        for name in ("TkDefaultFont", "TkTextFont"):
            tkfont.nametofont(name).configure(family="Malgun Gothic", size=11)
        self.todo = (lambda sid: sid in pending) if args.fast else (lambda sid: sid not in done)
        self.idx = next((i for i, x in enumerate(items) if self.todo(x["sid"])), 0)
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        self.status = ttk.Label(top, text="")
        self.status.pack(side="left")
        ttk.Label(root, text="요약 문장", padding=(8, 0)).pack(anchor="w")
        self.sent = tk.Text(root, wrap="word", height=3, font=("Malgun Gothic", 14), padx=10, pady=8, background="#eef4ff")
        self.sent.pack(fill="x", padx=8)
        ttk.Label(root, text="인용한 리뷰 (노란색 = 인용 구절)", padding=(8, 6, 0, 0)).pack(anchor="w")
        self.rev = tk.Text(root, wrap="word", font=("Malgun Gothic", 12), padx=10, pady=8)
        self.rev.tag_configure("q", background="#fff2a8")
        self.rev.tag_configure("h", font=("Malgun Gothic", 11, "bold"), foreground="#555")
        self.rev.pack(fill="both", expand=True, padx=8)
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="메모").pack(side="left")
        self.note = ttk.Entry(bar, width=60)
        self.note.pack(side="left", padx=6)
        ttk.Button(bar, text="[1] 충실", command=lambda: self.save("faithful")).pack(side="left", padx=4)
        ttk.Button(bar, text="[2] 불충실", command=lambda: self.save("unfaithful")).pack(side="left", padx=4)
        ttk.Button(bar, text="이전", command=self.prev).pack(side="left", padx=4)
        ttk.Label(root, text="기준: 문장의 내용이 인용한 리뷰에 실제로 있으면 충실. 과장·일반화·리뷰에 없는 내용이 하나라도 있으면 불충실.",
                  padding=8, foreground="#444").pack(anchor="w")
        root.bind("1", lambda e: self.save("faithful") if self.root.focus_get() is not self.note else None)
        root.bind("2", lambda e: self.save("unfaithful") if self.root.focus_get() is not self.note else None)
        self.show()

    def show(self):
        it = items[self.idx]
        n_done = sum(1 for x in items if not self.todo(x["sid"]))
        self.status.configure(text=f"{self.idx + 1} / {len(items)} · 완료 {n_done} · {it['scope']} · {it['type']}")
        for w in (self.sent, self.rev):
            w.configure(state="normal")
            w.delete("1.0", "end")
        self.sent.insert("1.0", it["text"])
        for c in it["citations"]:
            self.rev.insert("end", f"[리뷰 {c['review_id']}]\n", "h")
            text, q = c["review"], c["quote"].strip()
            pos = text.lower().find(q.lower())
            if pos >= 0:
                self.rev.insert("end", text[:pos])
                self.rev.insert("end", text[pos:pos + len(q)], "q")
                self.rev.insert("end", text[pos + len(q):] + "\n\n")
            else:
                self.rev.insert("end", text + "\n")
                self.rev.insert("end", f"(인용 구절: {q})\n\n", "q")
        for w in (self.sent, self.rev):
            w.configure(state="disabled")
        self.note.delete(0, "end")
        self.note.insert(0, done.get(it["sid"], {}).get("note", ""))
        self.t0 = time.monotonic()

    def save(self, verdict):
        it = items[self.idx]
        done[it["sid"]] = {"sid": it["sid"], "scope": it["scope"], "type": it["type"], "verdict": verdict,
                           "note": self.note.get().strip(), "seconds": f"{time.monotonic() - self.t0:.1f}",
                           "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "rechecked": "1" if args.fast or done.get(it["sid"], {}).get("rechecked") == "1" else ""}
        if args.fast:
            pending.discard(it["sid"])
        write()
        nxt = next((i for i in range(self.idx + 1, len(items)) if self.todo(items[i]["sid"])), None)
        if nxt is None:
            nxt = next((i for i, x in enumerate(items) if self.todo(x["sid"])), None)
        if nxt is None:
            ok = sum(1 for r in done.values() if r["verdict"] == "faithful")
            messagebox.showinfo("완료", f"{len(done)}개 검사 완료 · 충실 {ok}개 ({ok / len(done):.0%})\n{OUT.relative_to(ROOT)}")
            return
        self.idx = nxt
        self.show()

    def prev(self):
        if self.idx > 0:
            self.idx -= 1
            self.show()


root = tk.Tk()
App(root)
root.mainloop()
