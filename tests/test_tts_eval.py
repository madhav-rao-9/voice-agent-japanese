"""Tests for the AivisSpeech chunking (voicevox_tts.py) and the TTS eval's stall maths. No AivisSpeech or API key needed.

    uv run pytest
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evals.tts_latency import stalls  # noqa: E402
from voicevox_tts import plan_chunks, ScheduledChunker, tiny_first_tokenizer  # noqa: E402

TEXT = "へえ、それは面白いですね！昨日は駅前の新しい喫茶店に行ったんですか。どんな雰囲気でしたか。"


async def stream_chunks(chunker, text, piece=2):
    """Feed text a few characters at a time, as the eval does, and collect the chunks."""
    s = chunker.stream()
    for i in range(0, len(text), piece):
        s.push_text(text[i:i + piece])
    s.end_input()
    return [ev.token async for ev in s]


async def test_no_text_lost_or_reordered():
    for chunker in (ScheduledChunker([1], hard_first=6), ScheduledChunker([1, 20, 40], hard_first=6),
                    ScheduledChunker([float("inf")])):
        assert "".join(await stream_chunks(chunker, TEXT)) == TEXT
        assert "".join(chunker.tokenize(TEXT)) == TEXT


async def test_tiny_first_chunk():
    assert await stream_chunks(tiny_first_tokenizer(), TEXT) == ["へえ、", "それは面白いですね！", "昨日は駅前の新しい喫茶店に行ったんですか。", "どんな雰囲気でしたか。"]
    # no clause ends within 6 characters: cut there anyway
    assert (await stream_chunks(ScheduledChunker([1], hard_first=6), "昨日は駅前の新しい喫茶店に行きました。"))[0] == "昨日は駅前の"


async def test_chunks_grow():
    chunks = await stream_chunks(ScheduledChunker([1, 20, 40], hard_first=6), TEXT * 2)
    assert chunks[0] == "へえ、"
    assert all(len(c) >= 20 for c in chunks[1:-1])          # the last one is whatever was left


async def test_whole_reply_waits_for_the_end():
    assert await stream_chunks(ScheduledChunker([float("inf")]), TEXT) == [TEXT]
    assert plan_chunks(TEXT, 0, [float("inf")], None, final=False) == ([], TEXT)


def test_stalls():
    assert stalls([]) == (0.0, 0)
    # frames arrive faster than they play: no gaps
    assert stalls([(1.0, 0.5), (1.1, 0.5), (1.2, 0.5)]) == (0.0, 0)
    # second frame needed at 1.5 but arrives at 2.0: one 0.5 s gap, then playback continues from 2.0
    total, count = stalls([(1.0, 0.5), (2.0, 0.5), (2.4, 0.5)])
    assert count == 1 and abs(total - 0.5) < 1e-9
    # jitter under STALL_MIN_S is ignored
    assert stalls([(1.0, 0.5), (1.51, 0.5)]) == (0.0, 0)
