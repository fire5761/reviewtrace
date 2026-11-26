"""기준선 A: 키워드 사전 (config/keywords_v1.json).

사전 낱말은 유형 정의서 v0.1의 '포함' 칸에서만 가져왔고, min_hits 는 개발셋에서만 고른다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path


class KeywordClassifier:
    def __init__(self, path: Path, min_hits: int = 1):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.version = cfg["version"]
        self.min_hits = min_hits
        self.rules = {t: ([re.compile(p) for p in v["en"]], v["ko"]) for t, v in cfg["types"].items()}

    def hits(self, text: str) -> dict[str, int]:
        low = text.lower()
        out = {}
        for t, (pats, kos) in self.rules.items():
            n = sum(1 for p in pats if p.search(low)) + sum(1 for k in kos if k in text)
            if n:
                out[t] = n
        return out

    def predict(self, text: str) -> set[str]:
        return {t for t, n in self.hits(text).items() if n >= self.min_hits}
