import asyncio, io, re, wave
import aiohttp
from livekit.agents import tts, tokenize, utils, APIConnectionError, APIStatusError, APITimeoutError
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.agents.tokenize import token_stream
from livekit.agents.tokenize.tokenizer import TokenData
from livekit.agents.utils import shortuuid
from livekit import rtc

# cut after 。、！？ (plus any closing bracket), keeping the punctuation with the chunk
_JA_CHUNK = re.compile(r".+?(?:[。、！？!?\n]+[」』）)]*|$)", re.S)

def split_japanese(text: str) -> list[str]:
    return [c for c in _JA_CHUNK.findall(text) if c.strip()]

class JapaneseSentenceTokenizer(tokenize.SentenceTokenizer):
    def __init__(self, min_chunk_len: int = 4):
        self._min_chunk_len = min_chunk_len

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        return split_japanese(text)

    def stream(self, *, language: str | None = None) -> tokenize.SentenceStream:
        return token_stream.BufferedSentenceStream(
            tokenizer=split_japanese,
            min_token_len=self._min_chunk_len,
            min_ctx_len=self._min_chunk_len,
        )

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


def tiny_first_tokenizer() -> ScheduledChunker:
    """AivisSpeech can't stream: it renders a whole chunk before any audio, at ~0.4 s + ~0.05 s per
    character. So the first chunk is the first clause or 6 characters, whichever comes first, then one
    clause per chunk. evals/tts_latency.py: first audio 0.51 s p50 / 0.60 s p95, vs 0.89 / 2.47 s
    splitting on every 。、！？ with JapaneseSentenceTokenizer; growing later chunks caused gaps."""
    return ScheduledChunker([1], hard_first=6)


class VoicevoxTTS(tts.TTS):
    def __init__(self, speaker: int = 1, base_url: str = "http://127.0.0.1:50021"):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )
        self._speaker = speaker
        self._base_url = base_url

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "tts.ChunkedStream":
        return VoicevoxStream(self, text, conn_options=conn_options)

class VoicevoxStream(tts.ChunkedStream):
    def __init__(self, tts_instance, text, *, conn_options: APIConnectOptions):
        super().__init__(tts=tts_instance, input_text=text, conn_options=conn_options)

    async def _run(self, output_emitter) -> None:
        output_emitter.initialize(
            request_id=shortuuid(),
            sample_rate=24000,
            num_channels=1,
            mime_type="audio/pcm",
        )

        #errors are raised as LiveKit API errors so the framework retries them instead of dropping the audio
        session = utils.http_context.http_session()
        timeout = aiohttp.ClientTimeout(total=self._conn_options.timeout)
        try:
            async with session.post(
                f"{self._tts._base_url}/audio_query",
                params={"text": self._input_text, "speaker": self._tts._speaker},
                timeout=timeout,
            ) as r:
                if r.status >= 400:
                    raise APIStatusError(f"audio_query failed: {await r.text()}", status_code=r.status)
                query = await r.json()
            query["outputSamplingRate"] = 24000  # AivisSpeech defaults to 44.1kHz; emitter expects 24kHz

            async with session.post(
                f"{self._tts._base_url}/synthesis",
                params={"speaker": self._tts._speaker},
                json=query,
                timeout=timeout,
            ) as r:
                if r.status >= 400:
                    raise APIStatusError(f"synthesis failed: {await r.text()}", status_code=r.status)
                wav_bytes = await r.read()
        except asyncio.TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError(f"is AivisSpeech running at {self._tts._base_url}?") from e

        with io.BytesIO(wav_bytes) as buf:
            with wave.open(buf) as wf:
                sample_rate = wf.getframerate()
                n_channels = wf.getnchannels()
                pcm = wf.readframes(wf.getnframes())

        frame = rtc.AudioFrame(
            data=pcm,
            sample_rate=sample_rate,
            num_channels=n_channels,
            samples_per_channel=len(pcm) // (2 * n_channels),
        )
        output_emitter.push_frame(frame)
        output_emitter.flush()
