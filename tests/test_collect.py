import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json  # noqa: E402

from reviewtrace.collect import _strip, choose_pair, clean, fetch_negative, pii_check, window_counts  # noqa: E402

TS_2025_10_20 = 1760918400  # 2025-10-20 00:00 UTC


def rv(i, text, lang="english", up=False, ts=TS_2025_10_20):
    return {"recommendationid": str(i), "language": lang, "review": text, "voted_up": up,
            "timestamp_created": ts}


def test_strip_drops_author():
    r = _strip({"recommendationid": "1", "review": "x", "author": {"steamid": "76561198000000000",
                                                                    "playtime_at_review": 120}})
    assert "author" not in r and "steamid" not in r
    assert r["playtime_at_review_min"] == 120


def test_clean_rules():
    rows = [rv(1, "too short"),                       # 9자 → 10자 미만
            rv(2, "The boss runback is way too long"),
            rv(2, "The boss runback is way too long"),  # ID 중복
            rv(3, "the boss  runback is way too LONG"), # 같은 본문 중복
            rv(4, "Great game honestly", up=True),      # 추천 혼입
            rv(5, "보스까지 가는 길이 너무 길어요 정말로요", lang="koreana")]
    out, ex = clean(rows)
    assert [r["recommendationid"] for r in out] == ["2", "5"]
    assert ex["10자 미만"] == 1 and ex["리뷰 ID 중복"] == 1 and ex["같은 본문 중복"] == 1
    assert ex["추천 리뷰(혼입)"] == 1


def test_windows_and_pair():
    rows = [rv(i, "x" * 20, ts=TS_2025_10_20) for i in range(200)] + \
           [rv(1000 + i, "x" * 20, ts=TS_2025_10_20 + 30 * 86400) for i in range(180)]
    wins = [{"patch_date": "2025-10-14", "start": "2025-10-14", "end": "2025-11-06", "days": 24, "excluded": ""},
            {"patch_date": "2025-11-07", "start": "2025-11-07", "end": "2025-12-06", "days": 30, "excluded": ""},
            {"patch_date": "2026-03-16", "start": "2026-03-16", "end": "2026-04-14", "days": 30, "excluded": ""}]
    wc = window_counts(rows, wins)
    assert [w["negatives_en_ko"] for w in wc] == [200, 180, 0]
    p = choose_pair(wc)
    assert p["chosen"]["A"] == "2025-10-14" and p["chosen"]["B"] == "2025-11-07"
    assert p["chosen"]["diff"] == 0.1


def test_pair_none_when_diff_too_big():
    wc = [{"patch_date": "a", "excluded": "", "negatives_en_ko": 400},
          {"patch_date": "b", "excluded": "", "negatives_en_ko": 200}]
    assert choose_pair(wc)["chosen"] is None


def test_pii_check(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"review": "id 76561198000000000"}\n', encoding="utf-8")
    assert "SteamID64 형식 숫자 1건" in pii_check([p])[0]


class _Resp:
    def __init__(self, data, status=200):
        self.status_code, self._d = status, data

    def json(self):
        return self._d

    def raise_for_status(self):
        pass


def test_fetch_negative_new_api_pages_and_params():
    pages = {"*": {"response": {"cursor": "c1", "reviews": [
                {"recommendationid": "1", "voted_up": False, "review": "bad",
                 "author": {"steamid": "76561198000000000", "playtime_at_review": 5}}]}},
             "c1": {"response": {"cursor": "c1", "reviews": []}}}
    sent = []

    def fake_get(url, params, **kw):
        body = json.loads(params["input_json"])
        sent.append(body)
        assert "api.steampowered.com/IUserReviewsService/GetAppReviews" in url
        assert kw["allow_redirects"] is False
        return _Resp(pages[body["cursor"]])

    rows, st = fetch_negative(1030300, "koreana", sleep=0, get=fake_get, log=lambda m: None)
    assert [r["recommendationid"] for r in rows] == ["1"] and "author" not in rows[0]
    assert sent[0]["review_type"] == 2 and sent[0]["languages"] == ["koreana"]
    assert sent[0]["filter"] == 1 and sent[0]["purchase_type"] == 1
    assert st["pages"] == 2


def test_clean_masks_steamid_in_text():
    out, _ = clean([rv(1, "add me 76561198000000000 for coop help please")])
    assert "7656119" not in out[0]["review"] and "[STEAMID]" in out[0]["review"]
