"""Cascaded live backend for self-hosted speech: speech-to-text, a chat model
with tools, then text-to-speech, instead of one realtime speech model.

    mic PCM -> EnergyVAD -> batch STT (one request per utterance)
            -> chat model (OpenAI-compatible, streamed, tools, newest frame)
            -> sentences -> TTS (/v1/audio/speech, PCM 24 kHz) -> audio_out

Made for VoiceStudio and a vLLM gateway, but any OpenAI-compatible
`/v1/audio/transcriptions`, `/v1/audio/speech` and `/v1/chat/completions`
servers work. Spec: `voicestudio:<chat model>`. Addresses:

- chat: `base_urls.vllm` / FREEFALL_VLLM_BASE_URL (key: VLLM_API_KEY, optional)
- speech: `base_urls.voicestudio` / FREEFALL_VOICESTUDIO_BASE_URL, falling
  back to the chat address (key: VOICESTUDIO_API_KEY, optional)

Speech is half duplex by default: while the agent's reply is playing, the
microphone does not open a new utterance, so the speaker is not heard as the
user. FREEFALL_VOICESTUDIO_BARGE_IN=1 (with a headset) lets the user talk
over the reply, which stops it.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any, AsyncIterator, Sequence

import httpx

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
        voice: str = "default",
        language: str = "",
        reasoning_effort: str = "",
        silence_ms: int = 500,
        barge_in: bool = False,
        speak: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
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
        if self.speak:
            self._ack_task = asyncio.create_task(self._ack_audio())

    async def close(self) -> None:
        self._cancel_reply()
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
        return time.monotonic() < self._playing_until

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        for ev in self.vad.feed(resample_pcm16(pcm, rate, STT_RATE), emit_speech=False):
            if ev.kind == "start":
                if self.playing() or (self._reply is not None and not self._reply.done()):
                    if not self.barge_in and self.playing():
                        # Half duplex: the speaker, not the user. Drop it.
                        self.vad = EnergyVAD(rate=STT_RATE, hangover_ms=self.vad.hangover_ms)
                        return
                    self._interrupt()
                self._emit("activity", active=True)
            elif ev.kind == "end":
                self._emit("activity", active=False)
                task = asyncio.create_task(self._transcribe(ev.pcm))
                self._stt_tasks.add(task)
                task.add_done_callback(self._stt_tasks.discard)

    async def _transcribe(self, pcm: bytes) -> None:
        if len(pcm) < STT_RATE * 2 * 0.3:  # under 0.3 s: a click, not speech
            return
        try:
            text = (await self.stt.transcribe(pcm, STT_RATE)).strip()
        except Exception as exc:
            self._emit("error", text=f"speech-to-text failed: {type(exc).__name__}: {exc}"[:200])
            return
        if not text:
            return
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


def create(model: str, config, **kw) -> VoiceStudioBackend:
    language = getattr(config, "stt_language", "") or os.environ.get("FREEFALL_VOICESTUDIO_LANGUAGE", "")
    return VoiceStudioBackend(
        model or DEFAULT_MODEL,
        chat_base_url=config.base_url("vllm"),
        chat_key=config.api_key("vllm"),
        speech_base_url=config.base_url("voicestudio"),
        speech_key=config.api_key("voicestudio"),
        voice=os.environ.get("FREEFALL_VOICESTUDIO_VOICE", "default"),
        language=language or "en",
        reasoning_effort=getattr(config, "reasoning_effort", ""),
        silence_ms=max(500, int(kw.get("silence_ms") or 0)),
        barge_in=os.environ.get("FREEFALL_VOICESTUDIO_BARGE_IN") == "1",
    )
