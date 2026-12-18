"""Cascaded live backend for self-hosted speech: speech-to-text, a chat model
with tools, then text-to-speech, instead of one realtime speech model.

    mic PCM -> live STT stream (VoiceStudio, ?pcm=1), or when the server
               cannot take PCM: EnergyVAD -> batch STT per utterance
            -> chat model (OpenAI-compatible, streamed, tools, newest frame)
            -> sentences -> TTS (/v1/audio/speech, PCM 24 kHz) -> audio_out

Made for VoiceStudio and a vLLM gateway, but any OpenAI-compatible
`/v1/audio/transcriptions`, `/v1/audio/speech` and `/v1/chat/completions`
servers work. Spec: `voicestudio:<chat model>`. Addresses:

- chat: `base_urls.vllm` / FREEFALL_VLLM_BASE_URL (key: VLLM_API_KEY, optional)
- speech: `base_urls.voicestudio` / FREEFALL_VOICESTUDIO_BASE_URL, falling
  back to the chat address (key: VOICESTUDIO_API_KEY, optional)

The live stream is used when its session.started says it reads PCM;
otherwise (and if the stream drops) each utterance goes to the batch
endpoint. FREEFALL_VOICESTUDIO_STREAM=0 always uses batch.

Speech is half duplex by default: while the agent's reply is playing, the
microphone does not open a new utterance, so the speaker is not heard as the
user. FREEFALL_VOICESTUDIO_BARGE_IN=1 (with a headset) lets the user talk
over the reply, which stops it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Sequence
from urllib.parse import urlencode

import httpx
from websockets.asyncio.client import connect as ws_connect

from ..audio.stt import OpenAITranscription
from ..audio.vad import EnergyVAD
from ..providers.base import ProviderError
from ..types import Frame, ToolSpec
from .base import LiveEvent, resample_pcm16

STT_RATE = 16_000
TTS_RATE = 24_000  # /v1/audio/speech response_format=pcm
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
# Messages kept besides the system prompt; older ones are dropped from the front.
KEEP_MESSAGES = 30
# A sentence ends at . ! ? or a line break followed by space; TTS starts then.
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
MIN_SENTENCE = 12  # characters: shorter pieces wait for more text
MAX_TTS_CHARS = 4000
# Said the moment a reply starts acting without having said anything, so the
# user hears an answer while the tools run (synthesized once, then cached).
ACK = "One moment."
# Seconds after the end of speech to wait for the live stream's transcript
# before sending that utterance to the batch endpoint instead (the stream can
# miss audio, e.g. while VoiceStudio loads its model after a restart).
STREAM_GRACE_S = 4.0
# The stream may send no utterance final while audio keeps flowing (the
# Whisper path re-transcribes the whole session about every 2 s as a partial
# and finalizes only when bytes stop). So after the user stops, the first
# partial that comes this long after the end of speech is taken as the
# utterance (its words not answered yet); the stream's final is then dropped.
PARTIAL_AFTER_S = 0.4
# A final is the stream's settled text: wait this long after the end of
# speech for one before a partial answers instead.
FINAL_WAIT_S = 3.0
# The client plays the voice a little after the brain sends it, so the
# microphone stays muted this long after the estimated end of playback.
ECHO_TAIL_S = 0.8
# A heard utterance is the agent's own voice from the speakers when it is
# the last words of something it said, it started within ECHO_START_S of the
# microphone opening again, and it came within ECHO_WINDOW_S of that.
ECHO_START_S = 1.0
ECHO_WINDOW_S = 6.0
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
VOICE_PROMPT = (
    "\n\nYou talk with the user by voice: your text replies are spoken aloud. Answer in one or two short "
    "sentences, without lists, markdown, code or coordinates. Act with tools when the user asks you to do "
    "something; say briefly what you did."
)


def split_sentences(buf: str, final: bool = False) -> tuple[list[str], str]:
    """Complete sentences in `buf` (each at least MIN_SENTENCE characters,
    shorter ones joined to the next) and the rest. With `final` the rest is
    a sentence too."""
    out: list[str] = []
    start = 0
    for m in SENTENCE_END.finditer(buf):
        piece = buf[start : m.start()].strip()
        if len(piece) >= MIN_SENTENCE:
            out.append(piece)
            start = m.end()
    rest = buf[start:]
    if final and rest.strip():
        out.append(rest.strip())
        rest = ""
    return out, rest


def spoken(text: str) -> str:
    """Text as it should be read aloud: no markdown marks or links."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_`#>|]+", " ", text)
    return " ".join(text.split())[:MAX_TTS_CHARS]


class VoiceStudioBackend:
    max_fps = 0.5  # only the newest frame goes with each request
    audio_rate = STT_RATE
    prefers_crops = False  # every request carries one whole screen
    vendor = "voicestudio"
    speak_follows_client = True  # LiveAgent sets `speak` from live.start

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        chat_base_url: str,
        chat_key: str | None = None,
        speech_base_url: str = "",
        speech_key: str | None = None,
        stt_model: str = "whisper-1",
        tts_model: str = "omnivoice",
        voice: str = "",
        language: str = "",
        reasoning_effort: str = "",
        silence_ms: int = 500,
        barge_in: bool = False,
        speak: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        stream: bool = True,
        stream_connect: Callable[[str], Awaitable[Any]] | None = None,
    ):
        if not chat_base_url:
            raise ProviderError("voicestudio: no chat model address (set FREEFALL_VLLM_BASE_URL or base_urls.vllm)")
        self.model = model or DEFAULT_MODEL
        self.name = f"voicestudio:{self.model}"
        self.chat_url = chat_base_url.rstrip("/")
        self.speech_url = (speech_base_url or chat_base_url).rstrip("/")
        self._chat_key = chat_key
        self._speech_key = speech_key
        self.tts_model = tts_model
        self.voice = voice
        self.language = language
        self.reasoning_effort = reasoning_effort
        self.barge_in = barge_in
        self.speak = speak
        self.stt = OpenAITranscription(stt_model, speech_key, self.speech_url, "voicestudio", language)
        self.vad = EnergyVAD(rate=STT_RATE, hangover_ms=max(300, silence_ms))
        self._transport = transport
        self.stream = stream
        self._stream_connect = stream_connect or self._ws_connect
        self._ws: Any = None  # the live STT stream while it reads PCM
        self._ws_reader: asyncio.Task | None = None
        # Utterances: ended (local VAD), answered by the stream, and stream
        # finals still to drop because batch answered them instead.
        self._ended = 0
        self._answered = 0
        self._skip_finals = 0
        self.stream_grace_s = STREAM_GRACE_S
        self.partial_after_s = PARTIAL_AFTER_S
        self.final_wait_s = FINAL_WAIT_S
        # The stream's running text, when it last changed, and how much of it
        # was already answered as an utterance (partials grow until a final).
        self._partial = ""
        self._partial_at = 0.0
        self._partial_used = ""
        self._http: httpx.AsyncClient | None = None
        self._q: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._system = ""
        self._tools: list[dict] = []
        self._history: list[dict] = []
        self._frame: Frame | None = None
        self._reply: asyncio.Task | None = None
        self._stt_tasks: set[asyncio.Task] = set()
        self._results: dict[str, asyncio.Future] = {}
        # Until when the client is still playing the reply (monotonic seconds).
        self._playing_until = 0.0
        # What the agent said lately, with when its playback ends.
        self._spoken: list[tuple[str, float]] = []
        self._heard_at = 0.0  # when the user last started talking (local VAD)
        self._ack_pcm: bytes | None = None
        self._ack_task: asyncio.Task | None = None
        self.frames_sent = 0
        self.reconnects = 0

    # ------------------------------------------------------------- lifecycle
    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        self._system = system + VOICE_PROMPT
        self._tools = [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in tools
        ]
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), transport=self._transport)
        if self.speak and not self.voice:
            self.voice = await self._pick_voice()
        if self.speak:
            self._ack_task = asyncio.create_task(self._ack_audio())
        if self.stream:
            await self._open_stream()

    async def _pick_voice(self) -> str:
        """The first voice profile the server has. Its other names (the
        OpenAI aliases, "default") make up a new voice for each request."""
        assert self._http is not None
        try:
            r = await self._http.get(f"{self.speech_url}/audio/voices", headers=self._headers(self._speech_key))
            r.raise_for_status()
            for v in r.json().get("voices") or ():
                if v.get("type") == "profile" and v.get("voice_id"):
                    return str(v["voice_id"])
        except (httpx.HTTPError, ValueError, AttributeError):
            pass
        return "default"

    def stream_url(self) -> str:
        base = self.speech_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        return f"{base}/audio/transcriptions/stream?" + urlencode({"pcm": "1", "sr": str(STT_RATE)})

    def _ws_connect(self, url: str) -> Awaitable[Any]:
        return ws_connect(url, open_timeout=5, max_size=None, additional_headers=self._headers(self._speech_key))

    async def _open_stream(self) -> None:
        """Use the live stream only when the server says it reads PCM."""
        ws = None
        try:
            async with asyncio.timeout(6):
                ws = await self._stream_connect(self.stream_url())
            async with asyncio.timeout(6):
                started = json.loads(await ws.recv())
            if started.get("type") == "session.started" and str(started.get("input_format", "")).startswith(
                "audio/pcm"
            ):
                self._ws, ws = ws, None
                self._ws_reader = asyncio.create_task(self._read_stream(self._ws))
        except Exception:
            pass  # batch speech-to-text
        finally:
            if ws is not None:
                with contextlib.suppress(Exception):
                    await ws.close()

    async def _read_stream(self, ws: Any) -> None:
        try:
            async for msg in ws:
                try:
                    ev = json.loads(msg)
                except (TypeError, ValueError):
                    continue
                if ev.get("type") == "partial":
                    text = str(ev.get("text") or "").strip()
                    if text != self._partial:
                        self._partial, self._partial_at = text, time.monotonic()
                elif ev.get("type") == "final" and ev.get("final_kind") == "utterance":
                    used, self._partial, self._partial_used = self._partial_used, "", ""
                    if not (text := str(ev.get("text") or "").strip()):
                        continue
                    if used:
                        continue  # answered from its partials already
                    if self._skip_finals:
                        self._skip_finals -= 1  # too late: batch answered it
                        continue
                    self._answered += 1
                    self._utterance(text)
                elif ev.get("type") == "error":
                    self._emit("error", text=f"speech-to-text: {ev.get('message') or 'error'}"[:200])
        except Exception:
            pass
        if self._ws is ws:  # dropped, not closed by us: carry on with batch
            self._ws = None
            self._emit("error", text="live speech-to-text stream ended; using batch transcription")

    async def close(self) -> None:
        self._cancel_reply()
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.send(json.dumps({"type": "input_audio.end"}))
                await ws.close()
        if self._ws_reader is not None:
            self._ws_reader.cancel()
        if self._ack_task is not None:
            self._ack_task.cancel()
        for t in list(self._stt_tasks):
            t.cancel()
        http, self._http = self._http, None
        if http is not None:
            await http.aclose()
        self._q.put_nowait(LiveEvent("closed"))

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            ev = await self._q.get()
            yield ev
            if ev.kind == "closed":
                return

    def _emit(self, kind: str, **kw: Any) -> None:
        self._q.put_nowait(LiveEvent(kind, **kw))

    # ------------------------------------------------------------------ input
    def playing(self) -> bool:
        return time.monotonic() < self._playing_until + ECHO_TAIL_S

    def _said(self, text: str) -> None:
        now = time.monotonic()
        self._spoken = [(t, end) for t, end in self._spoken if end + ECHO_WINDOW_S > now]
        self._spoken.append((text, max(now, self._playing_until)))

    def _is_echo(self, text: str) -> bool:
        """Whether `text` is the tail of the agent's own words, heard as the
        microphone opened again (only a tail can outlast the mute)."""
        heard = [w.lower() for w in WORD.findall(text)]
        if not heard:
            return False
        now = time.monotonic()
        for said, end in self._spoken:
            opened = end + ECHO_TAIL_S
            if now > opened + ECHO_WINDOW_S or self._heard_at - opened > ECHO_START_S:
                continue
            words = [w.lower() for w in WORD.findall(said)]
            if words[-len(heard) :] == heard:
                return True
        return False

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        pcm = resample_pcm16(pcm, rate, STT_RATE)
        if self._ws is not None:
            # Half duplex: the stream hears silence while the reply plays.
            heard = bytes(len(pcm)) if self.playing() and not self.barge_in else pcm
            try:
                await self._ws.send(heard)
            except Exception:
                self._ws = None  # the reader reports it; batch from here on
        for ev in self.vad.feed(pcm, emit_speech=False):
            if ev.kind == "start":
                if self.playing() or (self._reply is not None and not self._reply.done()):
                    if not self.barge_in and self.playing():
                        # Half duplex: the speaker, not the user. Drop it.
                        self.vad = EnergyVAD(rate=STT_RATE, hangover_ms=self.vad.hangover_ms)
                        return
                    self._interrupt()
                self._heard_at = time.monotonic()
                self._emit("activity", active=True)
            elif ev.kind == "end":
                self._emit("activity", active=False)
                if self._ws is not None:
                    self._ended += 1
                    task = asyncio.create_task(self._await_stream(self._ended, ev.pcm))
                else:
                    task = asyncio.create_task(self._transcribe(ev.pcm))
                self._stt_tasks.add(task)
                task.add_done_callback(self._stt_tasks.discard)

    def _fresh_partial(self) -> str:
        """The words of the running partial after those already answered.
        Each partial is a fresh transcription, so earlier words can come back
        with other case or punctuation: words are compared, not characters."""
        used = len(WORD.findall(self._partial_used))
        spans = [m.start() for m in WORD.finditer(self._partial)]
        if used >= len(spans):
            return ""
        return self._partial[spans[used] :].strip() if used else self._partial.strip()

    async def _await_stream(self, n: int, pcm: bytes) -> None:
        """The stream should answer utterance `n`; if it stays silent, batch."""
        start = time.monotonic()
        deadline = start + self.stream_grace_s
        while time.monotonic() < deadline:
            if self._answered >= n or self._ws is None:
                break
            waited = time.monotonic() >= start + self.final_wait_s
            fresh_enough = self._partial_at >= start + self.partial_after_s
            if waited and fresh_enough and (text := self._fresh_partial()):
                self._answered = n
                self._partial_used = self._partial
                self._utterance(text)
                return
            await asyncio.sleep(0.05)
        if self._answered >= n:
            return
        self._answered = n
        if self._ws is not None:
            self._skip_finals += 1
        await self._transcribe(pcm)

    async def _transcribe(self, pcm: bytes) -> None:
        if len(pcm) < STT_RATE * 2 * 0.3:  # under 0.3 s: a click, not speech
            return
        try:
            text = (await self.stt.transcribe(pcm, STT_RATE)).strip()
        except Exception as exc:
            self._emit("error", text=f"speech-to-text failed: {type(exc).__name__}: {exc}"[:200])
            return
        if text:
            self._utterance(text)

    def _utterance(self, text: str) -> None:
        if self._is_echo(text):
            return  # the speakers, not the user
        self._emit("transcript_in", text=text, final=True)
        self._history.append({"role": "user", "content": text})
        self._start_reply()

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if "crop" in frame.meta:
            return False
        self._frame = frame
        self.frames_sent += 1
        return True

    async def send_text(self, text: str) -> None:
        self._history.append({"role": "user", "content": text})
        self._start_reply()

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        self._history.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)[:8000]})
        fut = self._results.get(call_id)
        if fut is not None and not fut.done():
            fut.set_result(result)

    # ------------------------------------------------------------------ reply
    def _start_reply(self) -> None:
        if self._reply is not None and not self._reply.done():
            self._interrupt()
        self._reply = asyncio.create_task(self._run_reply())

    def _cancel_reply(self) -> None:
        if self._reply is not None and not self._reply.done():
            self._reply.cancel()
        for fut in self._results.values():
            if not fut.done():
                fut.cancel()
        self._results.clear()

    def _interrupt(self) -> None:
        self._cancel_reply()
        self._playing_until = 0.0
        self._emit("interrupted")

    def messages(self) -> list[dict]:
        """System prompt, the recent history, and the newest screen with the
        last user message (older screens are never resent)."""
        history = self._history[-KEEP_MESSAGES:]
        # Never start on a tool result or an assistant turn whose results were cut.
        while history and history[0]["role"] != "user":
            history = history[1:]
        msgs: list[dict] = [{"role": "system", "content": self._system}, *history]
        if self._frame is not None:
            for i in range(len(msgs) - 1, 0, -1):
                if msgs[i]["role"] == "user":
                    image = {
                        "type": "image_url",
                        "image_url": {"url": f"data:{self._frame.mime};base64,{self._frame.b64()}"},
                    }
                    msgs[i] = {"role": "user", "content": [{"type": "text", "text": msgs[i]["content"]}, image]}
                    break
        return msgs

    def _headers(self, key: str | None) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def _run_reply(self) -> None:
        speech: asyncio.Queue[str | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speak(speech))
        said = False
        try:
            for _ in range(8):  # tool rounds in one reply
                text, calls = await self._complete(speech)
                msg: dict[str, Any] = {"role": "assistant", "content": text or None}
                if calls:
                    msg["tool_calls"] = calls
                self._history.append(msg)
                if not calls:
                    break
                if not text and not said:
                    await self._ack()
                said = True
                loop = asyncio.get_running_loop()
                waits = []
                for c in calls:
                    fut = self._results[c["id"]] = loop.create_future()
                    waits.append(fut)
                    try:
                        args = json.loads(c["function"]["arguments"] or "{}")
                    except ValueError:
                        args = {"_raw": c["function"]["arguments"]}
                    self._emit("tool_call", call_id=c["id"], name=c["function"]["name"], args=args)
                await asyncio.gather(*waits)
            speech.put_nowait(None)
            await speaker
            self._emit("turn_complete")
        except asyncio.CancelledError:
            speaker.cancel()
            raise
        except Exception as exc:
            speaker.cancel()
            self._emit("error", text=f"reply failed: {type(exc).__name__}: {exc}"[:200])
            self._emit("turn_complete")

    async def _complete(self, speech: asyncio.Queue[str | None]) -> tuple[str, list[dict]]:
        """One streamed chat completion. Text goes out as transcript deltas
        and, sentence by sentence, to `speech`. Returns (text, tool calls)."""
        body: dict[str, Any] = {"model": self.model, "messages": self.messages(), "stream": True, "max_tokens": 400}
        if self._tools:
            body["tools"] = self._tools
            body["tool_choice"] = "auto"
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        text, pending = "", ""
        calls: dict[int, dict] = {}
        assert self._http is not None
        async with self._http.stream(
            "POST", f"{self.chat_url}/chat/completions", json=body, headers=self._headers(self._chat_key)
        ) as r:
            if r.status_code >= 400:
                raise ProviderError(f"chat model HTTP {r.status_code}: {(await r.aread())[:200]!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    choice = (json.loads(data).get("choices") or [{}])[0]
                except ValueError:
                    continue
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    text += piece
                    self._emit("transcript_out", text=piece)
                    sentences, pending = split_sentences(pending + piece)
                    for s in sentences:
                        speech.put_nowait(s)
                for tc in delta.get("tool_calls") or ():
                    slot = calls.setdefault(
                        tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
        for s in split_sentences(pending, final=True)[0]:
            speech.put_nowait(s)
        out = [c for _, c in sorted(calls.items()) if c["function"]["name"]]
        for i, c in enumerate(out):
            c["id"] = c["id"] or f"call_{int(time.monotonic() * 1000)}_{i}"
        return text, out

    def _play(self, pcm: bytes) -> None:
        self._emit("audio_out", audio=pcm)
        start = max(time.monotonic(), self._playing_until)
        self._playing_until = start + len(pcm) / 2 / TTS_RATE

    async def _ack_audio(self) -> bytes:
        if self._ack_pcm is None:
            pcm = bytearray()
            async for chunk in self._tts(ACK):
                pcm += chunk
            self._ack_pcm = bytes(pcm)
        return self._ack_pcm

    async def _ack(self) -> None:
        if not self.speak:
            return
        if self._ack_pcm is None:
            # Made at connect; only a request faster than that waits here.
            if self._ack_task is not None and not self._ack_task.done():
                await asyncio.shield(self._ack_task)
            else:
                await self._ack_audio()
        if self._ack_pcm:
            self._emit("transcript_out", text=ACK + " ")
            self._play(self._ack_pcm)
            self._said(ACK)

    async def _tts(self, text: str) -> AsyncIterator[bytes]:
        """Speech for `text` as PCM16 24 kHz chunks of whole samples; nothing
        (and an error event) when the speech server fails."""
        body = {
            "model": self.tts_model,
            "input": text,
            "voice": self.voice,
            "response_format": "pcm",
            "stream_format": "audio",
        }
        if self.language:
            body["language"] = self.language
        assert self._http is not None
        try:
            async with self._http.stream(
                "POST", f"{self.speech_url}/audio/speech", json=body, headers=self._headers(self._speech_key)
            ) as r:
                if r.status_code >= 400:
                    self._emit("error", text=f"text-to-speech HTTP {r.status_code}")
                    return
                carry = b""
                async for chunk in r.aiter_bytes():
                    chunk, carry = carry + chunk, b""
                    if len(chunk) % 2:  # keep whole PCM16 samples
                        chunk, carry = chunk[:-1], chunk[-1:]
                    if chunk:
                        yield chunk
        except httpx.HTTPError as exc:
            self._emit("error", text=f"text-to-speech failed: {type(exc).__name__}")

    async def _speak(self, speech: asyncio.Queue[str | None]) -> None:
        """Say each sentence in order, streaming its audio as it arrives."""
        while (sentence := await speech.get()) is not None:
            if self.speak and (say := spoken(sentence)):
                async for chunk in self._tts(say):
                    self._play(chunk)
                self._said(say)


def create(model: str, config, **kw) -> VoiceStudioBackend:
    language = getattr(config, "stt_language", "") or os.environ.get("FREEFALL_VOICESTUDIO_LANGUAGE", "")
    return VoiceStudioBackend(
        model or DEFAULT_MODEL,
        chat_base_url=config.base_url("vllm"),
        chat_key=config.api_key("vllm"),
        speech_base_url=config.base_url("voicestudio"),
        speech_key=config.api_key("voicestudio"),
        # Empty: the server's first voice profile, so every reply sounds the same.
        voice=os.environ.get("FREEFALL_VOICESTUDIO_VOICE", ""),
        language=language or "en",
        reasoning_effort=getattr(config, "reasoning_effort", ""),
        silence_ms=max(500, int(kw.get("silence_ms") or 0)),
        barge_in=os.environ.get("FREEFALL_VOICESTUDIO_BARGE_IN") == "1",
        stream=os.environ.get("FREEFALL_VOICESTUDIO_STREAM") != "0",
    )
