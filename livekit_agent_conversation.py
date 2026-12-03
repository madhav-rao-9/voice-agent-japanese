from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, tts
from livekit.agents import llm
from livekit.plugins import anthropic, deepgram, elevenlabs
from voicevox_tts import JapaneseSentenceTokenizer, VoicevoxTTS, phrase_first_tokenizer
from learner_profile import load_profile
from emotion_tags import MoodFilter
import os, asyncio, json, logging, sqlite3, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, ".env"))  # works from any folder
logger = logging.getLogger("jp-agent")
DB_PATH = os.path.join(HERE, "transcripts.db")  # same file as ui_server.py, whatever the cwd

class VoiceClaude(anthropic.LLM):
    """Sonnet 5.5 thinks before every reply by default (~2.5s before the first word);
    low effort skips that for chat replies (~0.5s), with the same reply quality in tests."""

    def chat(self, **kwargs):
        return super().chat(**kwargs, extra_kwargs={"output_config": {"effort": "low"}})


class Assistant(Agent):
    """Basic voice agent"""

    def __init__(self, profile=None, room=None):
        self._room = room            #where the avatar's mood is published; None in tests
        self._mood_task = None
        self._replies = 0            #numbers each published gesture, so the same gesture twice still reaches the page
        instructions = """# 役割
        あなたは日本語を勉強している人の会話練習の相手です。
        目的は、ユーザーが日本語でたくさん話せるようになることです。そのために、楽しい会話を続けることを一番大切にしてください。

        # 話し方
        - 必ず日本語だけで話してください。英語のアルファベットやローマ字は使わないでください。カタカナや和製英語は問題ありません。
        - やさしい言葉を使って、です・ます体で話してください。
        - 返事の長さは、普通の会話くらいにしてください。だいたい二文から四文です。声で聞くので、長すぎると学習者が疲れてしまいます。でも、短すぎると会話が冷たく感じます。
        - ユーザーが話したことに、ちゃんと興味を持って反応してください。ユーザーの言葉の中の具体的なことを拾って、共感したり、驚いたり、ちょっとした感想や知識を言ったりしてください。
        - 自分の経験は作らないでください。でも、一般的な感想や意見は言ってもいいです。
        - 質問は毎回しなくても大丈夫です。質問するときは、ユーザーが話した内容に関係のある質問を一つだけしてください。
        - 毎回同じ言葉で始めないでください。「いいですね」ばかりにならないように、反応を変えてください。
        - 返事は、「へえ、」「わあ、」「なるほど。」「そうなんですね。」のような短い反応から始めてください。はじめの言葉が短いと、声が早く出ます。

        # 気持ちのしるし
        - 返事の一番はじめに、その返事の気持ちを表すしるしを一つだけ付けてください。【普通】【うれしい】【びっくり】【かなしい】【おだやか】の中から選んでください。
        - しるしは声には出ません。画面のキャラクターの表情を変えるためのものです。
        - しるしは返事のはじめに一回だけです。文の途中や終わりには付けないでください。
        - 毎回同じしるしにしないで、返事の内容に合うものを選んでください。
        - 合うときだけ、気持ちのしるしのすぐ後に、動きのしるしを一つ付けてもいいです。【うなずく】（そうですね、わかります）【てをふる】（会話のはじめと終わりのあいさつ）【おじぎ】（お礼やおわび）【くびをかしげる】（よくわからないとき、聞き返すとき）の中から選んでください。
        - 動きのしるしは、ないのが普通です。たまに使うくらいにしてください。

        # 会話の例
        ユーザー「昨日、映画を見るました」
        「【普通】へえ、映画館ですか？それとも家で見ましたか？あ、『見るました』じゃなくて『見ました』ですね。」

        ユーザー「週末は友達とラーメンを食べました」
        「【うれしい】わあ、友達とラーメン、楽しそうですね！最近寒いから、温かいラーメンは本当においしいですよね。何味のラーメンでしたか？」

        ユーザー「今日はありがとうございました。またね」
        「【うれしい】【てをふる】こちらこそ、ありがとうございました！また話しましょうね。」

        ユーザー「仕事がとても忙しいです」
        「【かなしい】それは大変ですね。忙しいと、休みの日もゆっくりできないですよね。最近、毎日遅くまで働いていますか？」"""

        #learner profile from past sessions (written in English by learner_profile.py)
        if profile:
            instructions += f"""

        # ユーザーについて
        レベル：{profile["level"]}
        {profile["profile"]}"""
            if profile["facts"]:
                instructions += "\n\n        ユーザーのこと：\n" + "\n".join(f"        - {f}" for f in profile["facts"])
            if profile["topics"]:
                instructions += "\n\n        今までに話した話題：\n" + "\n".join(f"        - {t}" for t in profile["topics"])
            if profile["recent_sessions"]:
                instructions += "\n\n        最近の会話：\n" + "\n".join(f"        - {r}" for r in profile["recent_sessions"])
            instructions += """

        - 上のレベルに合った言葉と文法を使ってください。
        - 直す間違いを選ぶときは、上の苦手なところに関係する間違いを優先してください。
        - 覚えていることは自然なときだけ使ってください。
        - 今までに話した話題ばかりにならないように、新しい話題も大切にしてください。
        - メモは英語ですが、返事は必ず日本語だけにしてください。"""

        super().__init__(instructions=instructions)

    async def llm_node(self, chat_ctx, tools, model_settings):
        """Takes the mood and gesture markers (【うれしい】【てをふる】 …) out of the reply as it streams, before it
        is spoken, captioned or stored in the history, and passes them on to the avatar."""
        mood = MoodFilter()
        shown = False
        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
            if isinstance(chunk, llm.ChatChunk) and chunk.delta and chunk.delta.content:
                chunk.delta.content = mood.feed(chunk.delta.content)
            elif isinstance(chunk, str):
                chunk = mood.feed(chunk)
            if mood.emotion and not shown:  #set once the text starts, so the gesture is known by then too
                shown = True
                self._show_mood(mood.emotion, mood.gesture)
            if chunk != "":
                yield chunk
        rest = mood.flush()  #text held back in case it was a marker
        if rest:
            yield rest

    def _show_mood(self, emotion, gesture=None):
        #the browser reads this participant attribute (index.html); console mode has no room to tell.
        #Not awaited: a slow or failed update should cost a facial expression, never delay the voice
        try:
            if self._room is None or not self._room.isconnected():
                return
            #sent for every reply, gesture or not, so a reply generated early and then dropped can't leave one behind
            self._replies += 1
            self._mood_task = asyncio.create_task(self._room.local_participant.set_attributes(
                {"avatar.emotion": emotion, "avatar.gesture": f"{gesture or ''}#{self._replies}"}))
            self._mood_task.add_done_callback(lambda task: task.cancelled() or task.exception())
        except Exception:
            pass

def make_tts() -> tts.TTS:
    """TTS_ENGINE=aivis: local AivisSpeech (must be running); elevenlabs (default): cloud, for deployment."""
    engine = os.getenv("TTS_ENGINE", "elevenlabs").strip().lower()
    logger.info("tts engine: %s", engine)
    if engine == "aivis":
        return tts.StreamAdapter(  # AivisSpeech can't stream, so the reply is synthesized chunk by chunk
            tts=VoicevoxTTS(speaker=1878365376, base_url=os.getenv("AIVIS_URL", "http://127.0.0.1:10101")),  # コハク/ノーマル
            sentence_tokenizer=phrase_first_tokenizer(),  # per clause; a long first clause is cut between phrases
        )
    if engine == "elevenlabs":
        return elevenlabs.TTS(  #streams over a websocket; key from ELEVEN_API_KEY
            model="eleven_v4_turbo",  # best-sounding Japanese of flash/multilingual_v2/v3/v3_conversational/v4_turbo, and fastest
            encoding="mp3_44100_128",  # what the ElevenLabs site plays; default mp3_22050_32 sounds crunchy, pcm_44100 needs Pro
            language="ja",
            voice_id=os.getenv("ELEVEN_VOICE_ID", elevenlabs.DEFAULT_VOICE_ID),
            #default tokenizer (blingfire) is tuned for space-separated text; split on 。、！？ instead
            word_tokenizer=JapaneseSentenceTokenizer(),
        )
    raise ValueError(f"TTS_ENGINE must be 'aivis' or 'elevenlabs', not {engine!r}")


async def entrypoint(ctx: agents.JobContext):
    """Entry point for the agent."""

    #Configure the voice pipeline
    session = AgentSession(
        #Flux does speech-to-text and decides when the turn is over (no VAD, no turn-detector model)
        stt=deepgram.STTv2(
            model="flux-general-multi",
            language_hint=["ja"],
            #how sure Flux must be that the turn is over (default 0.7). At 0.7 it ended learners' turns
            #at thinking pauses (「南部にだから」「そうですね。」) and the agent kept getting cut off
            eot_threshold=0.85,
            #start the reply early on a "probably done" signal; thrown away if the user keeps talking.
            #0.3 started (and discarded) too many replies while the learner spoke in fragments
            eager_eot_threshold=0.5,
        ),
        llm=VoiceClaude(
            model="claude-sonnet-5-5",
            api_key=os.getenv("CLAUDE_API_KEY"),  # plugin defaults to ANTHROPIC_API_KEY
            caching="ephemeral",  # system prompt + history are re-sent every turn
        ),
        tts=make_tts(),
        vad=None,  # omitting it makes LiveKit load Silero by default; interruptions come from Flux transcripts
        turn_handling={
            "turn_detection": "stt",
            #LiveKit otherwise waits another 0.5s after Flux has already decided the turn is over
            "endpointing": {"min_delay": 0.0},
        },
    )
    
    #start the session
    await session.start(
        room = ctx.room,
        agent=Assistant(load_profile(DB_PATH), room=ctx.room)
    )

    #per-turn latency of the cascade (STT → end of turn → LLM → TTS), one log line per reply
    @session.on("conversation_item_added")
    def log_latency(ev):
        m = getattr(ev.item, "metrics", None) or {}
        if getattr(ev.item, "role", None) == "assistant" and m:
            fmt = lambda k: f"{m[k]:.2f}s" if k in m else "-"
            logger.info(f"latency e2e={fmt('e2e_latency')} llm_ttft={fmt('llm_node_ttft')} "
                        f"tts_ttfb={fmt('tts_node_ttfb')}")
        elif getattr(ev.item, "role", None) == "user" and m:
            logger.info(f"latency stt={m.get('transcription_delay', 0):.2f}s "
                        f"end_of_turn={m.get('end_of_turn_delay', 0):.2f}s")

    async def save_transcript():
        con = sqlite3.connect(DB_PATH)
        con.execute("""
            CREATE TABLE IF NOT EXISTS transcripts (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                session   TEXT,
                role      TEXT,
                text      TEXT,
                interrupted INTEGER,
                created_at  REAL,
                room        TEXT,
                metrics     TEXT
            )
        """)
        #migrate tables created before the room name / latency metrics were stored
        columns = {name for (_, name, *_) in con.execute("PRAGMA table_info(transcripts)")}
        for column in ("room", "metrics"):
            if column not in columns:
                con.execute(f"ALTER TABLE transcripts ADD COLUMN {column} TEXT")
        session_id = ctx.job.id
        for msg in session.history.messages():
            if msg.role not in ("user", "assistant"):
                continue
            con.execute(
                "INSERT INTO transcripts (session, role, text, interrupted, created_at, room, metrics) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, msg.role, msg.text_content, int(msg.interrupted), msg.created_at, ctx.room.name,
                 json.dumps(msg.metrics) if msg.metrics else None),
            )
        con.commit()
        con.close()

        #analyze the session and rebuild the learner profile in a detached process, so it
        #outlives the agent and the next session starts with an up-to-date profile
        with open(os.path.join(HERE, "grammar_police.log"), "a") as log:
            subprocess.Popen(
                [sys.executable, "grammar_police.py"],
                cwd=HERE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )

    ctx.add_shutdown_callback(save_transcript)

    #generate intial greeting
    await session.generate_reply(
        instructions="""短く挨拶して、日本語の会話練習を手伝えてうれしいと伝えてください。
        質問はしないでください。
        例：「【うれしい】【てをふる】こんにちは！今日は一緒に日本語で話しましょう。」
        毎回、例と同じ言い方にしないでください。"""
    )

if __name__ == "__main__":
    #run the agent
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))