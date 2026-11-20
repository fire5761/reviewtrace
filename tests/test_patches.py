import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.patches import build_windows, is_patch  # noqa: E402


def news(d, t):
    return {"date": d, "title": t, "tags": []}


def test_is_patch():
    assert is_patch(news("2026-01-01", "Patch 1.0.2 notes"))
    assert is_patch(news("2026-01-01", "Hotfix"))
    assert not is_patch(news("2026-01-01", "Thank you for 1 year!"))
    assert not is_patch(news("2026-01-01", "Update 1.2 Sneak Peek: New Area"))
    assert not is_patch(news("2026-01-01", "Update 1.1.0.18 on the Test Branch"))
    assert is_patch(news("2026-01-01", "Patch Notes 1.2.0.3"))


def test_window_rules():
    items = [news("2025-09-10", "Patch A"),   # 출시 직후 30일 → 제외
             news("2025-11-01", "Patch B"),   # 다음 패치(11-20)로 잘림
             news("2025-11-20", "Patch C"),   # 30일 전체
             news("2026-11-15", "Patch D")]   # 기간 미종료 → 제외
    w = build_windows(items, "2025-09-04", None, today=date(2026, 11, 20))
    assert w[0].excluded == "출시 직후 30일"
    assert w[1].cut_by_next_patch and w[1].end == "2025-11-19" and w[1].days == 19
    assert w[2].days == 30 and w[2].end == "2025-12-19" and w[2].excluded == ""
    assert w[3].excluded == "기간이 아직 안 끝남"


def test_hist_month_split():
    hist = {"rollup_type": "month", "rollups": [{"date": "2025-11-01", "up": 0, "down": 300}]}
    w = build_windows([news("2025-11-01", "Patch")], "2025-01-01", hist, today=date(2026, 1, 1))
    assert w[0].hist_down_est == 300
