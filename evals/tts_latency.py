"""TTS latency eval: AivisSpeech chunking strategies vs ElevenLabs.

    uv run python evals/tts_latency.py                      # every config, 3 repeats
    uv run python evals/tts_latency.py --only aivis-current,eleven-v4-turbo --repeats 1
    uv run python evals/tts_latency.py --chars-per-sec 0    # text arrives all at once
    uv run python evals/tts_latency.py --save-wav           # one sample per config, to listen to

Each config gets the same Japanese replies, pushed into `tts.stream()` a couple of characters
at a time at a simulated Claude speed, exactly as the agent's LLM output reaches the TTS.
Times are measured from the first text pushed:

  first_audio  first audio frame out (same as LiveKit's tts_ttfb in the agent's latency logs)
  stall_s      audible gaps: playback starts at first_audio, and a stall is a frame arriving
               after the player needed it
  done         last frame out
  audio_s      length of the reply's audio

AivisSpeech can't stream (it renders a whole chunk before returning any audio), so its configs
differ only in how the reply is cut into chunks. Needs AivisSpeech on 127.0.0.1:10101 for the
aivis-* configs and ELEVEN_API_KEY for eleven-*. Results go to evals/results/ (gitignored).
"""

import argparse
import asyncio
import json
import os
import statistics as st
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from livekit.agents import tokenize, tts, utils  # noqa: E402
from livekit.agents.tokenize.tokenizer import TokenData  # noqa: E402
from livekit.plugins import elevenlabs  # noqa: E402

from voicevox_tts import JapaneseSentenceTokenizer, VoicevoxTTS, split_japanese  # noqa: E402

AIVIS_URL = "http://127.0.0.1:10101"
AIVIS_SPEAKER = 1878365376       # コハク/ノーマル, as the agent used
RESULTS = ROOT / "evals" / "results"
PIECE = 2                        # characters per simulated LLM text delta
STALL_MIN_S = 0.02               # gaps shorter than one frame of jitter don't count

# Replies in the agent's style: an opening reaction, 2–4 sentences, です・ます, one question.
REPLIES = [
    "へえ、それは面白いですね！昨日は駅前の新しい喫茶店に行ったんですか。どんな雰囲気でしたか。",
    "なるほど、南インドの料理が好きなんですね。辛さはどのくらいでしたか？",
    "わあ、すごいですね。毎日日本語を勉強しているんですか。どうやって続けていますか。",
    "そうなんですね。ロボットの腕を作るプロジェクトは、とても楽しそうです。どんな部品を使っていますか？",
    "いいですね！週末は友達と映画を見たんですね。どんな映画でしたか。",
    "あ、それは大変でしたね。仕事が忙しいときは、ゆっくり休むことも大切ですよ。今日は少し休めましたか？",
    "うん、わかります。アニメの早口のせりふは聞き取りにくいですよね。字幕なしで見ることも多いですか？",
    "へえ、シリコンバレーでは新しい人工知能の会社が多いんですね。一番気になる会社はどこですか。",
    "ちなみに、「早い話すとき」は「早口で話すとき」と言うと自然ですよ。とても上手に話せていますね。",
    "それはよかったです！朝ごはんにパンとコーヒーを食べたんですね。いつも同じものを食べますか？",
]


# --- chunking strategies --------------------------------------------------------

def plan_chunks(buf: str, emitted: int, schedule: list[float], hard_first: int | None,
                final: bool) -> tuple[list[str], str]:
    """Cut the complete chunks off the front of `buf`. Returns (chunks, rest).

    Chunk k must be at least schedule[min(k, len-1)] characters, made of whole clauses
    (split on 。、！？). A clause counts as complete once text after it has arrived. The first
    chunk is also cut after `hard_first` characters if no clause has ended by then, so audio can
    start before the first 、. `final` flushes whatever is left as the last chunk.
    """
    chunks: list[str] = []
    while buf:
        k = emitted + len(chunks)
        clauses = split_japanese(buf)
        complete = clauses if final else clauses[:-1]
        if k == 0 and hard_first and not complete and len(buf) >= hard_first:
            chunks.append(buf[:hard_first])
            buf = buf[hard_first:]
            continue
        target = schedule[min(k, len(schedule) - 1)]
        size, n = 0, 0
        for c in complete:
            size, n = size + len(c), n + 1
            if size >= target:
                break
        if n and (size >= target or final):
            chunk = "".join(complete[:n])
            chunks.append(chunk)
            buf = buf[buf.find(chunk) + len(chunk):]    # split_japanese drops whitespace-only pieces
        else:
            break
    return chunks, buf


class ScheduledChunkStream(tokenize.SentenceStream):
    def __init__(self, schedule: list[float], hard_first: int | None):
        super().__init__()
        self._schedule, self._hard_first = schedule, hard_first
        self._buf, self._emitted = "", 0

    def _emit(self, final: bool) -> None:
        chunks, self._buf = plan_chunks(self._buf, self._emitted, self._schedule,
                                        self._hard_first, final)
        for c in chunks:
            self._event_ch.send_nowait(TokenData(token=c))
        self._emitted += len(chunks)

    def push_text(self, text: str) -> None:
        self._check_not_closed()
        self._buf += text
        self._emit(final=False)

    def flush(self) -> None:
        self._emit(final=True)

    def end_input(self) -> None:
        self.flush()
        self._do_close()

    async def aclose(self) -> None:
        self._do_close()


class ScheduledChunker(tokenize.SentenceTokenizer):
    def __init__(self, schedule: list[float], hard_first: int | None = None):
        self._schedule, self._hard_first = schedule, hard_first

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        return plan_chunks(text, 0, self._schedule, self._hard_first, final=True)[0]

    def stream(self, *, language: str | None = None) -> tokenize.SentenceStream:
        return ScheduledChunkStream(self._schedule, self._hard_first)


def _aivis(tokenizer: tokenize.SentenceTokenizer) -> tts.TTS:
    return tts.StreamAdapter(tts=VoicevoxTTS(speaker=AIVIS_SPEAKER, base_url=AIVIS_URL),
                             sentence_tokenizer=tokenizer)


def _eleven(model: str) -> tts.TTS:
    # same settings as the agent (livekit_agent_conversation.py)
    return elevenlabs.TTS(model=model, encoding="mp3_44100_128", language="ja",
                          voice_id=os.getenv("ELEVEN_VOICE_ID", elevenlabs.DEFAULT_VOICE_ID),
                          word_tokenizer=JapaneseSentenceTokenizer())


CONFIGS = {
    "aivis-current": lambda: _aivis(JapaneseSentenceTokenizer()),      # what the agent used
    "aivis-tiny-first": lambda: _aivis(ScheduledChunker([1], hard_first=6)),
    "aivis-tiny-grow": lambda: _aivis(ScheduledChunker([1, 20, 40], hard_first=6)),
    "aivis-whole": lambda: _aivis(ScheduledChunker([float("inf")])),   # one request per reply
    "eleven-v4-turbo": lambda: _eleven("eleven_v4_turbo"),             # what the agent uses
}


# --- measuring ------------------------------------------------------------------

def stalls(frames: list[tuple[float, float]]) -> tuple[float, int]:
    """frames: (arrival time, duration) in arrival order. Playback starts with the first frame
    and plays continuously; returns (total silent gap, number of gaps) caused by late frames."""
    if not frames:
        return 0.0, 0
    play_at, total, count = frames[0][0], 0.0, 0
    for arrival, duration in frames:
        if arrival - play_at > STALL_MIN_S:
            total, count = total + arrival - play_at, count + 1
        play_at = max(play_at, arrival) + duration
    return total, count


@dataclass
class Run:
    config: str
    reply: int
    first_audio: float
    done: float
    audio_s: float
    stall_s: float
    stall_count: int


async def run_once(engine: tts.TTS, text: str, cps: float) -> tuple[list[tuple[float, float]], list]:
    stream = engine.stream()
    t0 = time.perf_counter()

    async def feed():
        for i in range(0, len(text), PIECE):
            stream.push_text(text[i:i + PIECE])
            if cps:
                await asyncio.sleep(PIECE / cps)
        stream.end_input()

    feeder = asyncio.create_task(feed())
    frames, raw = [], []
    try:
        async for ev in stream:
            frames.append((time.perf_counter() - t0, ev.frame.duration))
            raw.append(ev.frame)
    finally:
        await feeder
        await stream.aclose()
    return frames, raw


def summarize(runs: list[Run]) -> dict:
    out = {"n": len(runs)}
    for key in ("first_audio", "done", "audio_s", "stall_s", "stall_count"):
        v = sorted(getattr(r, key) for r in runs)
        out[key] = {"p50": st.median(v), "p95": v[min(len(v) - 1, round(0.95 * (len(v) - 1)))],
                    "mean": st.fmean(v)}
    return out


def save_wav(path: Path, frames: list) -> None:
    f = utils.combine_frames(frames)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(f.num_channels)
        w.setsampwidth(2)
        w.setframerate(f.sample_rate)
        w.writeframes(f.data.tobytes())


async def check_services(names: list[str]) -> None:
    if any(n.startswith("aivis") for n in names):
        try:
            async with aiohttp.ClientSession() as s, s.get(f"{AIVIS_URL}/version",
                                                           timeout=aiohttp.ClientTimeout(total=3)):
                pass
        except Exception:
            sys.exit(f"AivisSpeech isn't reachable at {AIVIS_URL}. Start it, or pass --only eleven-v4-turbo")
    if any(n.startswith("eleven") for n in names) and not os.getenv("ELEVEN_API_KEY"):
        sys.exit("ELEVEN_API_KEY is not set in .env. Add it, or pass --only with aivis-* configs")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help=f"comma-separated configs (default: all of {', '.join(CONFIGS)})")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--chars-per-sec", type=float, default=40,
                    help="simulated LLM output speed; 0 = all text at once (default 40)")
    ap.add_argument("--save-wav", action="store_true", help="save the first reply of each config")
    args = ap.parse_args()

    names = args.only.split(",") if args.only else list(CONFIGS)
    if unknown := [n for n in names if n not in CONFIGS]:
        sys.exit(f"unknown config(s): {', '.join(unknown)}. Choose from {', '.join(CONFIGS)}")
    await check_services(names)

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    runs: list[Run] = []
    async with utils.http_context.open():
        for name in names:
            engine = CONFIGS[name]()
            await run_once(engine, REPLIES[0], args.chars_per_sec)     # warm-up, discarded
            for rep in range(args.repeats):
                for i, text in enumerate(REPLIES):
                    frames, raw = await run_once(engine, text, args.chars_per_sec)
                    if not frames:
                        print(f"  {name} reply {i}: no audio")
                        continue
                    stall_s, stall_count = stalls(frames)
                    runs.append(Run(name, i, frames[0][0], frames[-1][0],
                                    sum(d for _, d in frames), stall_s, stall_count))
                    if args.save_wav and rep == 0 and i == 0:
                        save_wav(RESULTS / f"tts-{stamp}-{name}.wav", raw)
            await engine.aclose()
            r = summarize([x for x in runs if x.config == name])
            print(f"{name:18s} first_audio p50 {r['first_audio']['p50']:.2f}s p95 {r['first_audio']['p95']:.2f}s"
                  f" | stalls mean {r['stall_s']['mean']:.2f}s | done p50 {r['done']['p50']:.2f}s", flush=True)

    summary = {"chars_per_sec": args.chars_per_sec, "repeats": args.repeats,
               "configs": {n: summarize([x for x in runs if x.config == n]) for n in names}}
    base = RESULTS / f"tts-{stamp}"
    base.with_suffix(".jsonl").write_text("".join(json.dumps(r.__dict__) + "\n" for r in runs))
    base.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'config':18s} {'first audio p50':>16s} {'p95':>6s} {'stall mean':>11s} {'stalls':>7s} {'done p50':>9s}")
    for n, s in summary["configs"].items():
        print(f"{n:18s} {s['first_audio']['p50']:15.2f}s {s['first_audio']['p95']:5.2f}s"
              f" {s['stall_s']['mean']:10.2f}s {s['stall_count']['mean']:7.1f} {s['done']['p50']:8.2f}s")
    print(f"\nwrote {base}.jsonl and .summary.json"
          + (f", plus one .wav per config" if args.save_wav else ""))


if __name__ == "__main__":
    asyncio.run(main())
