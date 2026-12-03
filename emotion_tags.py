"""Mood markers for the avatar. The conversation prompt asks the LLM to start each reply with one marker,
e.g. 【うれしい】, optionally followed by a gesture marker, e.g. 【うれしい】【てをふる】. MoodFilter takes them
out of the streamed reply before anything is spoken, captioned or saved, and reports what they stood for.

    uv run python emotion_tags.py      # self-check
"""

#marker text -> VRM expression preset (neutral = no expression)
MOODS = {"普通": "neutral", "うれしい": "happy", "びっくり": "surprised", "かなしい": "sad", "おだやか": "relaxed"}
#marker text -> AvatarController gesture
GESTURES = {"うなずく": "nod", "てをふる": "wave", "おじぎ": "bow", "くびをかしげる": "tilt"}
OPEN, CLOSE = "【", "】"
MAX_LEN = 10  #longest marker text we wait for; a longer 【…】 is ordinary text


class MoodFilter:
    """Feed it the reply chunk by chunk; it returns the text that may go on, without mood markers.

    - 【…】s at the very start are always removed, known or not, so an invented marker is never read aloud.
    - Later on only known markers are removed; any other 【…】 is the speaker's own text and passes through.
    - `emotion` is None until the reply's first real text has been seen, then the first mood marker's emotion
      ("neutral" if there was none). `gesture` is the first leading gesture marker's gesture, or None.
      Both are final once `emotion` is set, because only markers before the text count.
    """

    def __init__(self):
        self.emotion = None
        self.gesture = None
        self._mood = None      #first leading mood marker, until the text starts
        self._held = ""        #text from a 【 that may still turn out to be a marker
        self._started = False  #some real text has gone out

    def feed(self, text: str) -> str:
        self._held += text
        out = []
        while self._held:
            if not self._started:
                self._held = self._held.lstrip()  #no blank before or after a leading marker
                if not self._held:
                    break
            start = self._held.find(OPEN)
            if start != 0:  #plain text up to the next 【 (or all of it)
                cut = len(self._held) if start == -1 else start
                out.append(self._held[:cut])
                self._held = self._held[cut:]
                self._begin()
                continue
            end = self._held.find(CLOSE)
            if end == -1 and len(self._held) <= MAX_LEN + 1:
                break  #might still be a marker: wait for more
            name = self._held[1:end].strip() if end != -1 else None
            if name is not None and len(name) <= MAX_LEN and (name in MOODS or name in GESTURES or not self._started):
                if not self._started:
                    if name in GESTURES:
                        self.gesture = self.gesture or GESTURES[name]
                    elif self._mood is None:
                        self._mood = MOODS.get(name, "neutral")
                self._held = self._held[end + 1:]
            else:  #not a marker: the bracket is text
                out.append(OPEN)
                self._held = self._held[1:]
                self._begin()
        return "".join(out)

    def flush(self) -> str:
        """End of the reply: whatever was still being held is text after all."""
        rest, self._held = self._held, ""
        if rest:
            self._begin()
        return rest

    def _begin(self):
        self._started = True
        if self.emotion is None:
            self.emotion = self._mood or "neutral"


if __name__ == "__main__":
    def run(chunks):
        f = MoodFilter()
        text = "".join(f.feed(c) for c in chunks) + f.flush()
        return text, f.emotion, f.gesture

    cases = [
        (["【うれしい】わあ、楽しそうですね！"], ("わあ、楽しそうですね！", "happy", None)),
        (["【", "うれ", "しい", "】", "わあ、", "楽しそう"], ("わあ、楽しそう", "happy", None)),       #marker split over chunks
        (list("【びっくり】へえ、そうですか？"), ("へえ、そうですか？", "surprised", None)),           #one character at a time
        (["こんにちは！今日も話しましょう。"], ("こんにちは！今日も話しましょう。", "neutral", None)),  #no marker
        (["【わくわく】いいですね。"], ("いいですね。", "neutral", None)),                             #unknown marker at the start: dropped
        (["\n【かなしい】 それは大変ですね。"], ("それは大変ですね。", "sad", None)),                  #whitespace around it
        (["【普通】そうですね。【うれしい】よかったです。"], ("そうですね。よかったです。", "neutral", None)),  #a second marker: removed, first one counts
        (["これは【重要】です。"], ("これは【重要】です。", "neutral", None)),                         #a bracket that isn't a marker stays
        (["【おだやか】ゆっくり", "で大丈夫です【"], ("ゆっくりで大丈夫です【", "relaxed", None)),     #reply ends on an open bracket
        (["【これはとても長い説明の文章です】はい。"], ("【これはとても長い説明の文章です】はい。", "neutral", None)),  #too long to be a marker
        (["【うれしい"], ("【うれしい", "neutral", None)),                                             #never closed
        ([""], ("", None, None)),
        #gestures
        (["【うれしい】【てをふる】こんにちは！"], ("こんにちは！", "happy", "wave")),
        (list("【普通】【くびをかしげる】どういう意味ですか？"), ("どういう意味ですか？", "neutral", "tilt")),  #longest name, one character at a time
        (["【おじぎ】【うれしい】ありがとうございます。"], ("ありがとうございます。", "happy", "bow")),  #gesture first: the mood still counts
        (["【うなずく】そうですね。"], ("そうですね。", "neutral", "nod")),                              #gesture without a mood
        (["【普通】はい。【うなずく】そうです。"], ("はい。そうです。", "neutral", None)),               #a gesture mid-reply: removed, not played
        (["【普通】【うなずく】【おじぎ】はい。"], ("はい。", "neutral", "nod")),                         #two gestures: the first counts
    ]
    failed = 0
    for chunks, want in cases:
        got = run(chunks)
        if got != want:
            failed += 1
            print(f"FAIL {chunks!r}\n  want {want!r}\n  got  {got!r}")
    print(f"{len(cases) - failed}/{len(cases)} cases pass")
    raise SystemExit(1 if failed else 0)
