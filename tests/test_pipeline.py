"""Tests for the code that writes grammar data and turns it into stats. No API key or Bunpro CSV needed.

    uv run pytest
"""
import os, sqlite3, sys, time
from datetime import date

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import grammar_police, stats  # noqa: E402

POINTS = {"N5-1": ("は", "topic marker", "https://bunpro.jp/grammar_points/1")}

#same columns as save_transcript() in livekit_agent_conversation.py
TRANSCRIPTS = """CREATE TABLE transcripts (id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, role TEXT, text TEXT,
                 interrupted INTEGER, created_at REAL, room TEXT, metrics TEXT)"""


def make_db(path, sessions):
    """sessions: {name: [(role, text), ...]}; returns {name: [row ids]}"""
    con = sqlite3.connect(path)
    con.execute(TRANSCRIPTS)
    grammar_police.init_db(con)
    ids, t = {}, time.time() - 3600
    for name, lines in sessions.items():
        for role, text in lines:
            t += 10
            cur = con.execute("INSERT INTO transcripts (session, role, text, interrupted, created_at, room) "
                              "VALUES (?, ?, ?, 0, ?, ?)", (name, role, text, t, f"room-{name}"))
            ids.setdefault(name, []).append(cur.lastrowid)
    con.commit()
    return con, ids


LONG = [("assistant", "こんにちは"), ("user", "昨日映画を見るました"), ("assistant", "へえ"),
        ("user", "私は学生です"), ("user", "大学で"), ("user", "日本語を勉強しています")]


def turn(ids, status="correct", issues=()):
    return {"turn_ids": ids, "text": "x", "corrected": "x", "status": status, "issues": list(issues)}


def test_save_feedback_drops_ids_the_session_does_not_own(tmp_path):
    con, ids = make_db(tmp_path / "t.db", {"A": LONG, "B": LONG})
    a, b = ids["A"], ids["B"]
    result = {"patterns": ["drops を"], "turns": [
        turn([a[1]], "incorrect", [{"type": "conjugation", "span": "見るました", "correction": "見ました",
                                    "note": "", "bunpro_key": "N5-1"}]),
        turn([a[3], a[4], a[5]]),            # grouped fragments -> stored on the last one
        turn([]),                            # empty: skipped, no crash
        turn([99999]),                       # made up: skipped
        turn([b[1]]),                        # another session's line: skipped
        turn([a[0]]),                        # the assistant's line: skipped
    ]}
    grammar_police.save_feedback(con, "A", result, POINTS)

    rows = con.execute("SELECT transcript_id, status, bunpro_key, bunpro_url FROM grammar_feedback ORDER BY id").fetchall()
    assert rows == [(a[1], "incorrect", "N5-1", POINTS["N5-1"][2]), (a[5], "correct", None, None)]
    assert con.execute("SELECT patterns FROM grammar_sessions WHERE session = 'A'").fetchone() == ('["drops を"]',)


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """grammar_police.main() on a scratch DB, with the API client and the CSV stubbed out."""
    monkeypatch.setattr(grammar_police, "DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(grammar_police, "load_grammar_points", lambda: POINTS)
    monkeypatch.setattr(grammar_police.anthropic, "Anthropic", lambda **kw: object())
    monkeypatch.setattr(grammar_police.learner_profile, "build_profile", lambda *a: None)
    calls = []

    def run(sessions, analyze):
        con, ids = make_db(grammar_police.DB_PATH, sessions)
        con.close()

        def fake_analyze(client, system, rows):
            calls.append(rows[0][0])
            return analyze(ids)
        monkeypatch.setattr(grammar_police, "analyze_session", fake_analyze)
        grammar_police.main()
        return sqlite3.connect(grammar_police.DB_PATH), ids, calls
    return run


def test_short_session_is_skipped_without_an_api_call(run_main):
    con, ids, calls = run_main({"tiny": [("assistant", "こんにちは"), ("user", "はい")]},
                               analyze=lambda ids: pytest.fail("short session was sent to the model"))
    assert calls == []
    assert con.execute("SELECT session, patterns FROM grammar_sessions").fetchall() == [("tiny", None)]
    assert con.execute("SELECT COUNT(*) FROM grammar_feedback").fetchone() == (0,)


def test_failed_save_is_rolled_back_and_retried_later(run_main):
    #second turn has no "issues" key: save_feedback fails after writing the first row
    bad = lambda ids: {"patterns": [], "turns": [turn([ids["A"][1]]), {"turn_ids": [ids["A"][3]], "status": "correct"}]}
    con, ids, calls = run_main({"A": LONG}, analyze=bad)
    assert calls == [ids["A"][0]]
    assert con.execute("SELECT COUNT(*) FROM grammar_feedback").fetchone() == (0,)
    assert con.execute("SELECT COUNT(*) FROM grammar_sessions").fetchone() == (0,)  # unmarked -> retried


def test_compute_stats_counts(tmp_path):
    con, ids = make_db(tmp_path / "t.db", {"A": LONG, "tiny": [("assistant", "やあ")]})
    a = ids["A"]
    grammar_police.save_feedback(con, "A", {"patterns": [], "turns": [
        turn([a[1]], "incorrect", [{"type": "particle", "span": "s", "correction": "c", "note": "", "bunpro_key": None}]),
        turn([a[3], a[4], a[5]]),
    ]}, POINTS)

    s = stats.compute_stats(con, POINTS)
    assert s["totals"]["sessions"] == 1        # the greeting-only block has no user lines
    assert s["totals"]["user_turns"] == 4
    assert [(p["rate"], p["turns"]) for p in s["correct_rate"]] == [(0.5, 2)]
    assert [(w["type"], w["count"]) for w in s["weak_spots"]] == [("particle", 1)]


def test_streaks():
    today = date(2026, 12, 10)
    assert stats.streaks(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-08", "2026-12-09"], today) == (3, 2)
    assert stats.streaks(["2026-12-09"], today) == (1, 1)   # yesterday still counts
    assert stats.streaks(["2026-12-07"], today) == (1, 0)   # a full missed day ends it
    assert stats.streaks([], today) == (0, 0)
