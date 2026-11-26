"""라벨링 도구 (6단계 개발셋, 7단계 시험셋, 11단계 재라벨).

실행:
  python scripts/label_tool.py --set dev              # 개발셋 50건 → labels/dev_v1_labels.csv
  python scripts/label_tool.py --set eval             # 시험셋 200건 → labels/eval_v1_labels.csv
  python scripts/label_tool.py --set dev --relabel    # 7일 뒤 재라벨 → labels/dev_v1_relabel.csv (첫 라벨은 보여 주지 않음)

- 한 건 저장할 때마다 파일에 바로 쓴다. 창을 닫았다가 다시 열면 이어서 한다.
- 시간은 리뷰가 화면에 보인 순간부터 저장까지 잰다. 쉬는 동안은 '일시정지'를 누른다.
- 단축키: 1–9 = T01–T09, 0 = T10, Ctrl+Enter = 저장하고 다음
- 영어 리뷰는 data/clean/translations_ko.jsonl 이 있으면 원문 아래에 참고용 한국어 번역을 보여 준다.
  라벨은 원문 기준으로 정한다.
"""
import argparse
import sys
import time
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import font as tkfont
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.labeling import (label_path, load_items, load_types, make_row, parse_guide,  # noqa: E402
                                  read_labels, validate, write_labels, write_timing_log)

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=["dev", "eval"], required=True)
ap.add_argument("--relabel", action="store_true")
args = ap.parse_args()

types = load_types(ROOT)
guide_version = types["guide_version"]
guide = parse_guide((ROOT / "docs" / f"type_definition_{guide_version}.md").read_text(encoding="utf-8"))
items = load_items(ROOT, args.set, args.relabel)
order = [x["review_id"] for x in items]
out_path = label_path(ROOT, args.set, args.relabel)
saved = read_labels(out_path)
type_ids = [t["id"] for t in types["types"]]


class App:
    def __init__(self, root):
        self.root = root
        mode = "재라벨" if args.relabel else "첫 라벨"
        root.title(f"ReviewTrace 라벨링 — {args.set} {mode} (유형 정의서 {guide_version})")
        root.geometry("1280x900")
        for name in ("TkDefaultFont", "TkTextFont"):
            tkfont.nametofont(name).configure(family="Malgun Gothic", size=11)
        self.paused, self.t0, self.acc = False, time.monotonic(), 0.0
        self.idx = next((i for i, x in enumerate(items) if x["review_id"] not in saved), len(items) - 1)

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        self.status = ttk.Label(top, text="")
        self.status.pack(side="left")
        self.timer = ttk.Label(top, text="")
        self.timer.pack(side="right")

        body = ttk.Frame(root, padding=(8, 0))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        ttk.Label(left, text="원문 (라벨은 원문 기준)").pack(anchor="w")
        self.text = tk.Text(left, wrap="word", font=("Malgun Gothic", 13), height=12, padx=10, pady=10)
        self.text.pack(fill="both", expand=True)
        ttk.Label(left, text="참고용 한국어 번역 (AI 번역 · 판단은 원문으로)").pack(anchor="w", pady=(6, 0))
        self.ko = tk.Text(left, wrap="word", font=("Malgun Gothic", 12), height=10, padx=10, pady=8,
                          background="#fbf8ee")
        self.ko.pack(fill="both", expand=True)
        right = ttk.Frame(body, padding=(12, 0))
        right.pack(side="right", fill="y")

        self.vars = {}
        for i, tid in enumerate(type_ids):
            key = str((i + 1) % 10)
            v = tk.BooleanVar()
            self.vars[tid] = v
            name = next(t["name"] for t in types["types"] if t["id"] == tid)
            ttk.Checkbutton(right, text=f"[{key}] {tid} {name}", variable=v,
                            command=self.on_change).pack(anchor="w", pady=2)
        ttk.Label(right, text="기타 사유").pack(anchor="w", pady=(10, 0))
        self.note = ttk.Combobox(right, values=types["other_notes"], state="disabled", width=14)
        self.note.pack(anchor="w")
        self.none = tk.BooleanVar()
        ttk.Checkbutton(right, text="불만 유형 없음 (labels = [])", variable=self.none,
                        command=self.on_change).pack(anchor="w", pady=(12, 2))
        self.unc = tk.BooleanVar()
        ttk.Checkbutton(right, text="확신 낮음 (uncertain = 1)", variable=self.unc).pack(anchor="w", pady=2)
        ttk.Button(right, text="저장하고 다음 (Ctrl+Enter)", command=self.save_next).pack(fill="x", pady=(16, 4))
        ttk.Button(right, text="이전", command=self.prev).pack(fill="x", pady=2)
        self.pause_btn = ttk.Button(right, text="일시정지", command=self.toggle_pause)
        self.pause_btn.pack(fill="x", pady=2)

        self.guide = tk.Text(root, wrap="word", height=11, font=("Malgun Gothic", 10), padx=8, pady=6,
                             background="#f4f4f4")
        self.guide.pack(fill="x", padx=8, pady=8)
        for tid in type_ids:
            g = guide.get(tid, {})
            self.guide.insert("end", f"{tid} {g.get('name', '')}: {g.get('definition', '')} "
                                     f"| 경계: {g.get('boundary', '')}\n")
        self.guide.configure(state="disabled")

        for i, tid in enumerate(type_ids):
            root.bind(str((i + 1) % 10), lambda e, t=tid: self.toggle(t))
        root.bind("<Control-Return>", lambda e: self.save_next())
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.show()
        self.tick()

    def elapsed(self):
        return self.acc + (0 if self.paused else time.monotonic() - self.t0)

    def tick(self):
        done = sum(1 for r in order if r in saved)
        self.status.configure(text=f"{self.idx + 1} / {len(items)}번째 리뷰  ·  저장 {done}건  ·  "
                                   f"언어 {items[self.idx]['language']}  ·  플레이 {items[self.idx]['playtime_bucket']}")
        self.timer.configure(text=("[일시정지] " if self.paused else "") + f"이 리뷰 {self.elapsed():.0f}초")
        self.root.after(500, self.tick)

    def show(self):
        it = items[self.idx]
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", it["review"])
        self.text.configure(state="disabled")
        self.ko.configure(state="normal")
        self.ko.delete("1.0", "end")
        self.ko.insert("1.0", it["ko"] or ("(한국어 원문 — 번역 없음)" if it["language"] == "koreana"
                                           else "(번역 없음)"))
        self.ko.configure(state="disabled")
        prev = saved.get(it["review_id"])
        labs = set(prev["labels"].split(";")) - {""} if prev else set()
        for tid, v in self.vars.items():
            v.set(tid in labs)
        self.none.set(bool(prev) and not labs)
        self.unc.set(bool(prev) and prev["uncertain"] == "1")
        self.note.set(prev["other_note"] if prev else "")
        self.acc = float(prev["seconds"]) if prev else 0.0
        self.t0 = time.monotonic()
        self.on_change()

    def toggle(self, tid):
        self.vars[tid].set(not self.vars[tid].get())
        self.on_change()

    def on_change(self):
        on = self.vars["T10"].get()
        self.note.configure(state="readonly" if on else "disabled")
        if not on:
            self.note.set("")

    def toggle_pause(self):
        if self.paused:
            self.t0, self.paused = time.monotonic(), False
            self.pause_btn.configure(text="일시정지")
        else:
            self.acc, self.paused = self.elapsed(), True
            self.pause_btn.configure(text="다시 시작")

    def current(self):
        return [t for t, v in self.vars.items() if v.get()]

    def save(self):
        labs = self.current()
        err = validate(labs, self.none.get(), self.note.get(), set(type_ids), types["other_notes"])
        if err:
            messagebox.showwarning("확인", err)
            return False
        it = items[self.idx]
        saved[it["review_id"]] = make_row(it, labs, self.note.get(), self.unc.get(), guide_version,
                                          datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                          self.elapsed())
        write_labels(out_path, saved, order)
        write_timing_log(ROOT)
        return True

    def save_next(self):
        if not self.save():
            return
        nxt = next((i for i in range(self.idx + 1, len(items)) if items[i]["review_id"] not in saved), None)
        if nxt is None:
            nxt = next((i for i, x in enumerate(items) if x["review_id"] not in saved), None)
        if nxt is None:
            messagebox.showinfo("완료", f"{len(items)}건을 모두 저장했습니다.\n{out_path.relative_to(ROOT)}")
            return
        self.idx = nxt
        self.show()

    def prev(self):
        if self.idx > 0:
            self.idx -= 1
            self.show()

    def on_close(self):
        done = sum(1 for r in order if r in saved)
        if messagebox.askokcancel("닫기", f"저장된 {done}/{len(items)}건은 파일에 있습니다. "
                                          "지금 화면의 저장하지 않은 선택은 사라집니다. 닫을까요?"):
            self.root.destroy()


root = tk.Tk()
App(root)
root.mainloop()
