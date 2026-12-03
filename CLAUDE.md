# Voice AI — Japanese Conversational Practice

## Project goal

A voice AI agent for improving Japanese conversational skill: talk freely, get gentle in-conversation corrections, and review mistakes afterwards against Bunpro grammar points. The agent remembers the learner across sessions through a learner profile.

## Stack

- **Runtime:** Python 3.10+, managed with `uv`
- **Voice pipeline:** LiveKit Agents framework (`livekit-agents`)
- **STT + turn-taking:** Deepgram Flux (`deepgram.STTv2`, model `flux-general-multi`, `language_hint=["ja"]`) via `livekit-plugins-deepgram`. Flux transcribes and decides when the user's turn is over (`turn_detection="stt"`, `endpointing.min_delay=0` so LiveKit adds no wait of its own; Flux's own silence fallback is 3 s). `eot_threshold=0.85` (default 0.7 ended turns at learners' thinking pauses) and `eager_eot_threshold=0.5` (starts the reply on Flux's "probably done" signal via LiveKit preemptive generation, discarded if the user keeps talking; 0.3 started too many). First Flux session at 0.7/0.3: replies 0.79–2.38 s, ≈1.5 s median. Replaced nova-3 + Silero VAD + `MultilingualModel` + a 0.5–5 s endpointing wait, which caused most of the 4–5 s replies
- **LLM (conversation):** Claude Sonnet 5.5 (`claude-sonnet-5-5`) via `livekit-plugins-anthropic`, key from `CLAUDE_API_KEY` (the plugin defaults to `ANTHROPIC_API_KEY`, so it is passed explicitly). `VoiceClaude` sends `output_config.effort = "low"`: by default Sonnet 5.5 thinks before every reply (first token ≈2.7–3.9s on a 30-turn conversation); low effort skips that (≈0.5–0.8s) with similar replies. `thinking: between_tools` was as fast but dropped the avatar's mood marker. Prompt caching is on (`caching="ephemeral"`)
- **TTS:** chosen by `TTS_ENGINE` in `.env` (`make_tts()` in `livekit_agent_conversation.py`): `elevenlabs` (default, for deployment) or `aivis` (local AivisSpeech at `AIVIS_URL`, default `http://127.0.0.1:10101`, speaker コハク/ノーマル `1878365376`; must be running). AivisSpeech can't stream, so it is wrapped in `tts.StreamAdapter` with `phrase_first_tokenizer()` from `voicevox_tts.py`: one clause per chunk (cut on 。、！？); a first clause still open after 12 characters (`PHRASE_FIRST`) is cut at a phrase boundary from BudouX (`split_phrases`), never inside a word. Each chunk is synthesized on its own and gets its own pitch contour, so a cut inside a word breaks its pitch accent: the earlier tiny-first chunker (hard cut after 6 characters) turned 「それはよかったです！」 into 「それはよかっ」+「たです！」. The prompt asks for a short opening reaction (へえ、/ なるほど。) so the first chunk is short anyway. ElevenLabs via `livekit-plugins-elevenlabs`, model `eleven_v4_turbo` (picked by ear over `eleven_flash_v2_5`, `eleven_multilingual_v2`, `eleven_v3`, `eleven_v3_conversational`; first audio ≈0.4s; goes through ElevenLabs' text-to-dialogue API), `language="ja"`, `encoding="mp3_44100_128"` (the highest-quality format on the Starter plan, and the one the ElevenLabs site plays; the default `mp3_22050_32` sounds crunchy; `pcm_44100` needs Pro), key from `ELEVEN_API_KEY`, voice from `ELEVEN_VOICE_ID` (plugin default voice if unset). Streams over a websocket; `JapaneseSentenceTokenizer` is passed as `word_tokenizer` because the default (blingfire) splits on spaces/Western punctuation. `avatar_test.html` uses AivisSpeech for its lip-sync check either way
- **No VAD:** `vad=None` is passed explicitly (omitting it makes LiveKit load Silero). Barge-in comes from Flux's interim transcripts, and LiveKit's adaptive interruption (LiveKit Cloud only, 401 locally) is never selected without a VAD
- **Grammar feedback:** `grammar_police.py` — Claude Sonnet 5.5 (`claude-sonnet-5-5`) reviews user turns in `transcripts.db`, maps mistakes to `bunpro_grammar_points.csv`, writes to the `grammar_feedback` table (including the turn's text and a full corrected sentence); one API call per session, tracked (with session-level patterns) in `grammar_sessions`
- **Learner profile:** `learner_profile.py` — one Sonnet call per rebuild (details below); injected into the agent's instructions under 「# ユーザーについて」 at session start

## Files

| File | Role |
|---|---|
| `livekit_agent_conversation.py` | The agent: `Assistant` (system prompt + injected profile; `llm_node` strips the mood and gesture markers and publishes them as `avatar.emotion` / `avatar.gesture`), `entrypoint` (pipeline config, greeting), shutdown callback that saves the transcript and starts `grammar_police.py` |
| `emotion_tags.py` | `MoodFilter`: removes the leading mood marker (【うれしい】 …) and optional gesture marker (【てをふる】 …) from a streamed reply and maps them to a VRM expression and an `AvatarController` gesture. `uv run python emotion_tags.py` runs its self-check |
| `voicevox_tts.py` | AivisSpeech `VoicevoxTTS` plugin (`/audio_query` → `/synthesis`, HTTP errors raised as LiveKit `APIError`s so they are retried); `JapaneseSentenceTokenizer` (splits on 。、！？, used for ElevenLabs); `plan_chunks` / `ScheduledChunker` (chunk-size schedules, optional phrase-boundary or hard first cut), `split_phrases` (BudouX) and `phrase_first_tokenizer()` (used for AivisSpeech) |
| `grammar_police.py` | Post-session grammar analysis; owns `grammar_feedback` / `grammar_sessions` schema and migrations; rebuilds the profile after analyzing |
| `learner_profile.py` | Builds and loads the learner profile; owns the `learner_profile` schema and migrations |
| `review.py` | CLI viewer for mistakes; `session_review()` returns one session as a dict (used by `ui_server.py`), `print_session()` renders it (also used by `grammar_police.py` for its log output) |
| `bunpro_grammar_points.csv` | `level,number,grammar,meaning,url`; keys are `"{level}-{number}"` (e.g. `N5-13`). Bunpro's content, so gitignored (`*.csv`) and never committed: on a new machine, export Bunpro's grammar list into this file next to the scripts. `load_grammar_points` raises a clear error when it's missing |
| `ui_server.py` | Browser UI backend (stdlib `http.server`): serves `index.html`, the avatar files (`/avatar/*.js`, `/models/avatar.vrm`, `/avatar-test`), `GET /api/token` (LiveKit token + new `jp-…` room), `GET /api/review?room=` (`saving` → `analyzing` → `done` + `review.session_review` data + `card`), `GET /api/stats` (`stats.compute_stats`) |
| `tests/test_pipeline.py` | pytest tests for `save_feedback` (untrusted model ids), the short-session skip, rollback on a failed save, `compute_stats` counts and `streaks`. Scratch SQLite DB and stubbed API/CSV, so no keys or CSV needed |
| `evals/tts_latency.py` | TTS latency eval: the same 10 Japanese replies, streamed in at a simulated Claude speed (40 chars/s), through each TTS setup via `tts.stream()`. Measures first audio, playback stalls and finish time per config (AivisSpeech chunking strategies via `ScheduledChunker` from `voicevox_tts.py`, and ElevenLabs as the agent uses it). Results in `evals/results/` (gitignored) |
| `tests/test_tts_eval.py` | pytest tests for the AivisSpeech chunking (`plan_chunks`, `ScheduledChunker`, `phrase_first_tokenizer`: short clauses go out whole, long ones are cut between phrases) and the eval's stall maths |
| `stats.py` | Progress statistics: `compute_stats()` (heatmap, streaks, weekly volume/accuracy/mistake types, correct rate, weak spots, fixed points, turn length) and `session_card()` for the end-of-session card. `uv run python stats.py` prints the JSON |
| `index.html` | Browser UI (Frutiger Aero theme: static marbled blue-green swirl background, glass pane, nav rail 練習/記録): one gel orb (`#btn`) is Start/Stop, shows the agent state by colour/motion and the mic level (`--level` on `#stage`); layout switches on `body[data-phase|data-state|data-view]`; live captions, end-of-session review with session card; Statistics view (`#stats`) with hand-written SVG charts. The native scrollbar of `#scroll` is hidden; `#sbar` is a clear glass pill placed by JS that shows while scrolling and can be dragged. Plain JS, `livekit-client` UMD pinned on jsDelivr. 3D avatar beside the captions (see Avatar) |
| `avatar/` | The avatar, as plain ES modules: `AvatarController.js` (the only thing a page talks to), `vrmLoader.js`, `lipSync.js` |
| `avatar_test.html` | The model on its own at `/avatar-test`: buttons for every emotion, agent state and gesture, mouth sliders, and a line spoken through AivisSpeech to check lip-sync |
| `models/` | The `.vrm` model (gitignored, `*.vrm`) |

## Data flow

1. Session runs (console or, later, browser). The agent loads the latest learner profile once, at session start.
2. On shutdown, every user/assistant message from `session.history` is inserted into `transcripts` with `session = ctx.job.id`.
3. The shutdown callback then starts `grammar_police.py` as a **detached** process (`start_new_session=True`, output appended to `grammar_police.log`), so analysis outlives the agent process.
4. `grammar_police.py` takes an exclusive `fcntl` lock on `transcripts.db.grammar.lock` (a second run waits, then picks up what's left), analyzes each session not in `grammar_sessions`, prints it via `review.print_session`, then calls `learner_profile.build_profile` if anything was analyzed.
5. The next session starts with the new profile.

## Database (`transcripts.db`, SQLite)

Never commit it — it contains personal conversations (`*.db` is gitignored). Schemas are created/migrated in code (`CREATE TABLE IF NOT EXISTS` + `ALTER TABLE ADD COLUMN` for missing columns); keep migrations additive so old databases keep working.

- **`transcripts`** — `id, session, role ('user'|'assistant'), text, interrupted, created_at, room, metrics`. `metrics` is the per-turn latency JSON from LiveKit (`ChatMessage.metrics`: `transcription_delay`, `end_of_turn_delay` on user rows; `llm_node_ttft`, `tts_node_ttfb`, `e2e_latency` on assistant rows; NULL on old rows). The agent also logs these as `latency …` lines. `room` is the LiveKit room name (added later, NULL on old rows); the browser UI uses it to find its session, since `session` is the job id. User text is raw STT output; consecutive user rows are often fragments of one utterance.
- **`grammar_feedback`** — one row per issue, or one row per issue-free turn. `transcript_id` is the *last* fragment of the turn. `status` ∈ `correct | incorrect | unnatural | asr_unclear`; `type` ∈ `particle | wa_ga | conjugation | filler | word_choice | register | other` (NULL on issue-free rows); `span → correction`, `note` (English, <15 words), `bunpro_key`/`bunpro_url` (only if the key exists in the CSV), `text` (whole grouped turn), `corrected` (whole turn corrected, same register). Rows from before `text`/`corrected` existed have them NULL.
- **`grammar_sessions`** — `session` (PK), `patterns` (JSON list of session-level habits), `analyzed_at`. A session in here is never re-analyzed; a failed analysis is not inserted, so it's retried next run. Sessions with fewer than `learner_profile.MIN_USER_LINES` (3) user lines are marked done with no patterns and no API call, so greeting-only sessions cost nothing and don't trigger a profile rebuild. The model's `turn_ids` are not trusted: ids that aren't this session's user lines are dropped (a turn left with none is skipped). If analysis or saving fails, the half-written rows are rolled back and the session stays unmarked, so it's retried next run.
- **`learner_profile`** — append-only, latest row wins: `level`, `profile` (~120-word English summary), `facts`, `topics`, `recent_sessions` (JSON lists), `created_at`.

## Prompting notes

- Conversation prompt is in Japanese; the injected profile is English with a note that replies must still be Japanese only.
- Agent style: です・ます, 2–4 sentences, react to specifics, at most one question, correct one mistake gently after responding to content, no invented personal experiences, no romaji/alphabet (output is spoken).
- Memory rule: 「覚えていることは自然なときだけ使ってください」 — use facts naturally, don't recite the profile; plus a nudge not to keep returning to old topics.
- Grammar analysis rules treat spoken Japanese leniently: casual/polite/keigo are all valid registers; natural particle drops, contractions (〜てる, 〜ちゃう), inverted order, fillers and sentence-final particles are not mistakes. `register` issues are only wrong keigo or jarring switches within one utterance. ASR errors → `asr_unclear`, no issues.
- Mood marker: each reply starts with one of 【普通】【うれしい】【びっくり】【かなしい】【おだやか】 (Japanese brackets, so it doesn't fight the no-alphabet rule). It may be followed by one gesture marker, 【うなずく】【てをふる】【おじぎ】【くびをかしげる】 (nod, wave, bow, tilt); the prompt says most replies have none. Only markers before the text count. `Assistant.llm_node` removes them before TTS, captions and `session.history`, so they are never spoken and never reach `transcripts.db`.
- Structured output: both Sonnet calls use `output_config={"format": {"type": "json_schema", ...}}` and raise if `stop_reason == "max_tokens"`.

### Learner profile details

- Input: recency-weighted weak spots from `grammar_feedback` (half-life 14 days, grouped by Bunpro key or issue type, top 8 with examples); correct/incorrect/unnatural ratios for the last 3 sessions with ≥3 user lines (the ones that get graded) vs earlier; recent session `patterns`; the full dialogue (both roles, last 150 lines each) of the last 2 sessions with ≥3 user lines (greeting-only sessions are skipped); the previous profile's `facts` and `topics`.
- Output: `level`, `profile`, `facts` (≤15, carried forward and updated when contradicted, only what the learner actually said), `topics` (≤15, most recent first), `recent_sessions` (one 1–2 sentence summary per session, newest first, with follow-up hooks).
- Level is inferred unless `JLPT_LEVEL` (e.g. `N4`) is set in `.env`.

## Running

```bash
uv run python livekit_agent_conversation.py console
```

Requires `DEEPGRAM_API_KEY`, plus `ELEVEN_API_KEY` (default `TTS_ENGINE=elevenlabs`) or a running AivisSpeech (`TTS_ENGINE=aivis`). No local model files are needed.

Grammar feedback runs automatically after each session (see Data flow). To run it by hand (or rebuild only the profile with `uv run python learner_profile.py`):

```bash
uv run python grammar_police.py
```

TTS latency eval (AivisSpeech must be running for `aivis-*` configs; `ELEVEN_API_KEY` for `eleven-*`; a full run uses ~3,500 ElevenLabs characters):

```bash
uv run python evals/tts_latency.py                 # all configs, 3 repeats
uv run python evals/tts_latency.py --only aivis-phrase-first,eleven-v4-turbo --repeats 1 --save-wav
```

Results on this Mac (2026-12-02, 30 replies per config, 40 chars/s; first audio is measured from the first text pushed, so it includes waiting for the first chunk's text):

| Config | First audio p50 / p95 | Stalls per reply (mean) | Done p50 |
|---|---|---|---|
| `aivis-current` (`JapaneseSentenceTokenizer`, the first AivisSpeech setup) | 0.89 / 2.47 s | 0.06 s | 3.10 s |
| `aivis-tiny-first` (first clause or a hard cut after 6 chars, then per clause; splits words) | 0.51 / 0.60 s | 0.15 s | 2.99 s |
| `aivis-tiny-grow` (tiny first, then ≥20, ≥40 chars) | 0.54 / 0.68 s | 0.74 s (gaps: a 20-char chunk renders slower than the tiny one plays) | 3.22 s |
| `aivis-whole` (one request) | 3.83 / 4.58 s | 0 | 3.83 s |
| `eleven-v4-turbo` (current agent) | 0.44 / 0.98 s | 0 | 2.06 s |

Re-run the same day with the phrase-boundary cut (30 replies per config):

| Config | First audio p50 / p95 | Stalls per reply (mean) | Done p50 |
|---|---|---|---|
| `aivis-current` | 0.91 / 2.44 s | 0.05 s | 2.96 s |
| `aivis-tiny-first` | 0.47 / 0.64 s | 0.15 s | 3.02 s |
| `aivis-phrase-first` (agent: per clause, a first clause over 12 chars cut between phrases) | **0.49 / 0.90 s** | 0.15 s | 3.06 s |
| `aivis-phrase-first-8` (same, over 8 chars) | 0.51 / 0.79 s | 0.17 s | 3.24 s |

Not cutting words costs ~0.02 s at p50 and ~0.26 s at p95. `aivis-current` is slow because `JapaneseSentenceTokenizer`'s minimum length (4) merges a short opener like 「へえ、」 into the next clause, so the first chunk is long; the chunkers here emit it on its own. None of the eval's replies has a first clause over 12 characters, so the phrase cut itself is covered by the unit tests, not these numbers.

Tests (no API keys or CSV needed):

```bash
uv run pytest
```

Review mistakes: each wrong sentence (✗ incorrect, △ unnatural), its corrected version (✓), the fixes, the Bunpro grammar points, and session patterns. `-n 3` shows the last 3 analyzed sessions:

```bash
uv run python review.py
```

All paths (`transcripts.db`, the CSV, `.env`) are resolved relative to the scripts, so they can be started from any folder.

Testing changes to analysis/profile code: copy `transcripts.db` to a scratch path and point `grammar_police.DB_PATH` / `load_profile(db_path)` at the copy, rather than writing to the real database.

## Browser UI (local first, deployable later)

Plain HTML + JS, no framework, no build step: start/stop, agent state + mic activity, live captions, and the session's mistakes shown when it ends.

### Running locally

```bash
livekit-server --dev                                   # once: brew install livekit
uv run python livekit_agent_conversation.py dev
uv run python ui_server.py                             # open http://localhost:8000 (UI_PORT to change)
```

### Local setup

- **LiveKit server:** `brew install livekit`, `livekit-server --dev` → `ws://127.0.0.1:7880`, key/secret `devkey`/`secret` (local only; never expose).
- **Agent:** run in `dev` mode instead of `console`: `uv run python livekit_agent_conversation.py dev`. It registers with the server and is auto-dispatched into new rooms. Needs `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` in `.env`.
- **`ui_server.py`**: tiny Python HTTP server that serves `index.html`, issues access tokens (`livekit-api` `AccessToken` with a room-join grant, new room name per session), and exposes the review data (reuse `review.py` query logic, return JSON) for the end-of-session view.
- **`index.html`**: `livekit-client` UMD build from a pinned CDN URL (global `LivekitClient`); fetch token → `createLocalAudioTrack()` (before joining, so a missing/denied mic is reported instead of a silent session) → `room.connect(url, token)` → `publishTrack` → attach the agent's remote audio track. Live captions via the transcription text stream (`room.registerTextStreamHandler("lk.transcription", ...)`): the agent sends one delta stream per `lk.segment_id`, the user's STT arrives as a new full-text stream per update, so the page accumulates per stream and replaces per segment. Agent state comes from the agent participant's `lk.agent.state` attribute. On disconnect, poll the review endpoint until `grammar_police.py` has finished that session.
- Mic access works on `http://localhost` without HTTPS (browsers treat localhost as a secure context).
- Keep server URL and keys in `.env`, never in code, so moving to LiveKit Cloud is a config change.

### Avatar

A VRM model (VRoid Studio export, VRM 0.x or 1.0) stands beside the captions and acts out the agent's state. three.js `0.180.0` and `@pixiv/three-vrm` `3.5.5` come from jsDelivr through the import map in `index.html` / `avatar_test.html` (keep the two in step); there is still no build step.

- **Boundary:** pages only call `AvatarController` — `load(url)`, `setActivity(idle|listening|thinking|speaking)`, `setEmotion(name, strength)`, `playGesture(nod|bow|tilt|wave, strength)`, `followAudio(mediaStreamTrack)`, `setEnabled(bool)`. Bones and expressions are never touched from `index.html`.
- **Cues:** `setState()` forwards `lk.agent.state`; the agent's audio track goes to `followAudio` (an analyser that is not connected to the speakers, so playback is untouched; RMS sets how far the mouth opens, capped at `MOUTH_MAX` 0.55 because every VRoid mouth shape at full weight is a shout; the vowel shape comes from the spectrum, see Lip sync below); the agent participant attribute `avatar.emotion` is shown while that reply is spoken and eases back to neutral 4 s later. The attribute only changes when the mood does, so the page re-applies the stored value on every `speaking`. `avatar.gesture` is `"<name>#<n>"` (empty name = none), sent for every reply with a new number, so a repeated gesture still arrives and a preemptive reply that was dropped can't leave one behind; the page plays it when that reply starts `speaking`. While the user talks, the page nods (half strength) when their interim transcript pauses for 0.6 s, at most every 2.5 s.
- **Lip sync** (`avatar/lipSync.js`): each frame, 12 MFCCs of the voice (the analyser's 1024-point FFT, 24 mel bands 100–5000 Hz) are compared with an average per vowel; the five mouth shapes (`aa ih ou ee oh`) are blended by a softmax over those distances and eased in the controller, with narrow vowels drawn smaller (`MOUTH_SIZE`). The averages were fitted on AivisSpeech コハク saying repeated syllables (かかかか, きききき, …, 10 consonants per vowel; AivisSpeech's `/audio_query` returns placeholder phoneme lengths, so real speech has no timing ground truth). On held-out consonants: the exact vowel ~40–50%, open (a/o) vs spread (i/e) ~75–85%, u weakest. Another voice may need refitting.
- **Motion is procedural** (no animation files): arms lowered from the T-pose, breathing, blinking, eyes on the viewer, a lean while listening, head up and away while thinking. Once thinking lasts 0.3 s (shorter would flick the hand up and straight down), the `POSES.think` pose fades in: index finger on the chin, other fingers curled, left forearm across the waist. Gestures (`GESTURES`) are short curves added on top of whatever the body is doing. Both are rotations added to the rest pose, exported so `/avatar-test` can tune them live (`import("/avatar/AvatarController.js")`). The arm angles were fitted to target wrist/elbow positions on this model (short arms for its head), so a new model may need them refitted.
- **Strengths:** VRoid expressions at full weight are stage faces (happy closes the eyes). `EMOTION_STRENGTH` in `index.html` tones them down; this model's expressions add up rather than override, so the controller also damps blink and mouth under `happy`.
- **Cost:** drawn at most 30 times a second, DPR ≤ 1.5, not at all on the Statistics view. It is always part of the practice view (no on/off switch); `/avatar-test` is the place to try it on its own.
- **Fallback:** if WebGL, the CDN or the model is missing, the page logs a warning and is the orb-only page.
- **Changing the model:** put the `.vrm` in `models/` and set `AVATAR_VRM` in `.env`; check it on `/avatar-test` first.

### Deployment (later)

| Piece | Local | Deployed |
|---|---|---|
| `index.html` | served by `ui_server.py` | any static host (HTTPS) |
| Token server | issues tokens to anyone | must authenticate the user first; the user ID goes into the token identity |
| LiveKit server | `livekit-server --dev` | LiveKit Cloud (simplest) or self-hosted (needs TLS + TURN) |
| Agent | `dev` on the Mac | same code in `start` mode on LiveKit Cloud agent hosting or a container host |
| TTS | `TTS_ENGINE=aivis` (local AivisSpeech) or `elevenlabs` | `elevenlabs` (AivisSpeech would need a GPU host) |
| DB | SQLite, single user | Postgres; add `user_id` to `transcripts`, `grammar_feedback`, `grammar_sessions`, `learner_profile`; `load_profile` must load by user instead of "latest row" |
| Grammar analysis | detached subprocess | background job/queue |

Also needed before sharing a public link: HTTPS everywhere (mic access requires it off localhost), login, and per-user usage limits (each session costs Deepgram + Claude + TTS minutes).

### Statistics

- **Practice blocks:** stats count sessions as rows of one `session` split on >30-minute gaps, because all old console runs share `session = 'console'`. Minutes are first-to-last row of a block (audio length isn't stored).
- Heatmap shades days by user lines (quantiles of active days); streaks stay alive until a full day is missed.
- Graded turns = distinct `grammar_feedback` turns excluding `asr_unclear` (same rule as `gather_stats`); weak spots reuse `recency_weight` and its key-or-type grouping.
- "Fixed" = Bunpro keys missed ≥2 times with no miss in the last 3 blocks that had ≥5 graded turns.
- Chart colors are CSS variables (issue types use a validated categorical order; the heatmap an aqua → leaf-green ramp) with light (day) and dark (night) values.

## Other planned features

- Avatar: a motion-capture idle loop (`.vrma`) instead of the sine-wave idle

## Env

`.env` is gitignored. Keys/config go there: `CLAUDE_API_KEY`, `DEEPGRAM_API_KEY`, `TTS_ENGINE` (`elevenlabs` default, or `aivis`), `ELEVEN_API_KEY`, optional `ELEVEN_VOICE_ID`, optional `AIVIS_URL`, optional `JLPT_LEVEL`, optional `AVATAR_VRM` (path to the model, default `models/Voice_Agent_Test.vrm`); for the browser UI also `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`.
