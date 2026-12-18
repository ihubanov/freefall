"""The VoiceStudio cascaded live backend, against fake HTTP servers (no network)."""

import array
import asyncio
import json
import math
import time
from io import BytesIO
from unittest.mock import AsyncMock

import httpx
from PIL import Image

from freefall.config import Config
from freefall.live import make_backend
from freefall.live.agent import TOOLS
from freefall.live.voicestudio import ACK, ECHO_START_S, VoiceStudioBackend, split_sentences, spoken
from freefall.types import Frame

PCM = b"\x01\x00" * 2400  # 0.1 s of 24 kHz speech audio


def sse(*chunks):
    lines = [f"data: {json.dumps({'choices': [{'delta': c}]})}" for c in chunks]
    return ("\n\n".join([*lines, "data: [DONE]"]) + "\n\n").encode()


def tool_call(name, args, call_id="call_1"):
    return {"tool_calls": [{"index": 0, "id": call_id, "function": {"name": name, "arguments": json.dumps(args)}}]}


class Servers:
    """Chat answers in order from `replies`; speech returns PCM for any text."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.chat_bodies = []
        self.speech_inputs = []
        self.speech_voices = []

    voices: list = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/voices"):
            return httpx.Response(200, json={"voices": self.voices})
        body = json.loads(request.content)
        if request.url.path.endswith("/chat/completions"):
            self.chat_bodies.append(body)
            return httpx.Response(200, content=sse(*self.replies.pop(0)))
        if request.url.path.endswith("/audio/speech"):
            self.speech_inputs.append(body["input"])
            self.speech_voices.append(body.get("voice"))
            return httpx.Response(200, content=PCM)
        return httpx.Response(404)


def backend(servers, **kw):
    return VoiceStudioBackend(
        "chat-model",
        chat_base_url="http://chat.test/v1",
        speech_base_url="https://speech.test/v1",
        transport=httpx.MockTransport(servers),
        **kw,
    )


def jpeg():
    b = BytesIO()
    Image.new("RGB", (64, 40), "black").save(b, "JPEG")
    return b.getvalue()


async def collect(b, until="turn_complete", on_tool=None):
    out = []
    async with asyncio.timeout(5):
        async for ev in b.events():
            out.append(ev)
            if ev.kind == "tool_call" and on_tool:
                await on_tool(ev)
            if ev.kind == until:
                return out
    return out


def test_sentences_wait_for_an_end_and_short_pieces_join_the_next():
    assert split_sentences("Sure. I opened the search field. Now typ") == (
        ["Sure. I opened the search field."],
        "Now typ",
    )
    assert split_sentences("Done") == ([], "Done")
    assert split_sentences("Done", final=True) == (["Done"], "")
    assert split_sentences("First line of text\nsecond") == (["First line of text"], "second")


def test_spoken_text_has_no_markdown():
    assert spoken("**Done**: see [the docs](https://x.test) `now`") == "Done : see the docs now"


def test_a_turn_acts_then_speaks_with_the_newest_screen():
    async def run():
        servers = Servers(
            [tool_call("act", {"lines": ['click @"Search"']})],
            [{"content": "I clicked "}, {"content": "the search field. "}, {"content": "Anything else?"}],
        )
        b = backend(servers)
        await b.connect("You are Freefall.", TOOLS)
        await b.send_frame(Frame(jpeg=jpeg(), width=64, height=40, t=0.0))
        await b.send_text("click search")

        async def answer(ev):
            assert (ev.name, ev.args) == ("act", {"lines": ['click @"Search"']})
            await b.send_tool_result(ev.call_id, ev.name, {"ok": True})

        events = await collect(b, on_tool=answer)
        await b.close()
        return servers, b, events

    servers, b, events = asyncio.run(run())
    kinds = [e.kind for e in events]
    assert kinds.index("tool_call") < kinds.index("turn_complete")
    text = "".join(e.text for e in events if e.kind == "transcript_out")
    assert text == f"{ACK} I clicked the search field. Anything else?"
    # The acknowledgement (made at connect) and one request per sentence.
    assert servers.speech_inputs == [ACK, "I clicked the search field.", "Anything else?"]
    assert sum(len(e.audio) for e in events if e.kind == "audio_out") == 3 * len(PCM)
    first, second = servers.chat_bodies
    assert first["model"] == "chat-model" and first["stream"] is True
    assert [t["function"]["name"] for t in first["tools"]] == [t.name for t in TOOLS]
    user = first["messages"][-1]
    assert user["role"] == "user" and user["content"][0] == {"type": "text", "text": "click search"}
    assert user["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # The second round carries the call and its result, and the screen only once.
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second["messages"][2]["tool_calls"][0]["function"]["name"] == "act"
    assert json.loads(second["messages"][3]["content"]) == {"ok": True}


def test_no_speech_requests_when_the_client_does_not_play_them():
    async def run():
        servers = Servers([{"content": "Hello there, how can I help?"}])
        b = backend(servers, speak=False)
        await b.connect("sys", [])
        await b.send_text("hi")
        events = await collect(b)
        await b.close()
        return servers, events

    servers, events = asyncio.run(run())
    assert servers.speech_inputs == []
    assert not [e for e in events if e.kind == "audio_out"]
    assert "".join(e.text for e in events if e.kind == "transcript_out") == "Hello there, how can I help?"


def loud(seconds, rate=24000):
    n = int(seconds * rate)
    return array.array("h", (int(0.3 * 32767 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(n))).tobytes()


def quiet(seconds, rate=24000):
    return b"\0" * (int(seconds * rate) * 2)


def test_an_utterance_is_transcribed_and_answered():
    async def run():
        servers = Servers([{"content": "Hi! What should I open?"}])
        b = backend(servers)
        b.stt.transcribe = AsyncMock(return_value="hello freefall")
        await b.connect("sys", [])
        for chunk in (quiet(0.5), loud(0.8), quiet(1.0)):
            for i in range(0, len(chunk), 4800):
                await b.send_audio(chunk[i : i + 4800], 24000)
        events = await collect(b)
        await b.close()
        return servers, b, events

    servers, b, events = asyncio.run(run())
    activity = [e.active for e in events if e.kind == "activity"]
    assert activity == [True, False]
    assert [(e.text, e.final) for e in events if e.kind == "transcript_in"] == [("hello freefall", True)]
    pcm, rate = b.stt.transcribe.call_args.args
    assert rate == 16000 and len(pcm) > 16000 * 2 * 0.5
    assert servers.chat_bodies[0]["messages"][-1] == {"role": "user", "content": "hello freefall"}


def test_the_agents_own_voice_does_not_open_an_utterance():
    async def run():
        b = backend(Servers())
        b.stt.transcribe = AsyncMock(return_value="echo")
        await b.connect("sys", [])
        b._playing_until = time.monotonic() + 10  # the reply is still playing
        voice = loud(1.0)
        for i in range(0, len(voice), 4800):
            await b.send_audio(voice[i : i + 4800], 24000)
        await b.close()
        return b, [e async for e in b.events()]

    b, events = asyncio.run(run())
    assert [e.kind for e in events] == ["closed"]
    b.stt.transcribe.assert_not_called()


def test_barge_in_stops_the_reply_when_turned_on():
    async def run():
        b = backend(Servers(), barge_in=True)
        await b.connect("sys", [])
        b._playing_until = time.monotonic() + 10
        voice = loud(0.5)
        for i in range(0, len(voice), 4800):
            await b.send_audio(voice[i : i + 4800], 24000)
        await b.close()
        return b, [e async for e in b.events()]

    b, events = asyncio.run(run())
    assert [e.kind for e in events][:2] == ["interrupted", "activity"]
    assert not b.playing()


def test_make_backend_reads_the_gateway_and_speech_addresses(monkeypatch):
    monkeypatch.setenv("FREEFALL_VLLM_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setenv("FREEFALL_VOICESTUDIO_BASE_URL", "https://speech.test/v1")
    monkeypatch.delenv("VOICESTUDIO_API_KEY", raising=False)
    b = make_backend("voicestudio:some/model", Config(), silence_ms=300)
    assert (b.name, b.chat_url, b.speech_url) == (
        "voicestudio:some/model",
        "https://gateway.test/v1",
        "https://speech.test/v1",
    )
    assert b.stt.base_url == "https://speech.test/v1" and not b.stt.key_missing
    assert b.vad.hangover_ms == 500


class FakeStream:
    """The live STT WebSocket: `started` first, then whatever `say` queues."""

    def __init__(self, input_format):
        self.inbox = asyncio.Queue()
        self.inbox.put_nowait(json.dumps({"type": "session.started", "input_format": input_format}))
        self.sent = []
        self.closed = False

    async def recv(self):
        return await self.inbox.get()

    async def send(self, data):
        self.sent.append(data)

    async def close(self):
        self.closed = True
        self.inbox.put_nowait(None)

    def say(self, event):
        self.inbox.put_nowait(json.dumps(event))

    def __aiter__(self):
        return self

    async def __anext__(self):
        msg = await self.inbox.get()
        if msg is None:
            raise StopAsyncIteration
        return msg


def streaming(servers, stream, **kw):
    urls = []

    async def connect(url):
        urls.append(url)
        return stream

    return backend(servers, stream_connect=connect, **kw), urls


def test_the_live_stream_is_used_when_it_reads_pcm():
    async def run():
        servers = Servers([{"content": "It is a text editor with one line."}])
        stream = FakeStream("audio/pcm;encoding=s16le;channels=1")
        b, urls = streaming(servers, stream)
        b.stt.transcribe = AsyncMock(return_value="unused")
        await b.connect("sys", [])
        voice = loud(0.5) + quiet(1.0)
        for i in range(0, len(voice), 4800):
            await b.send_audio(voice[i : i + 4800], 24000)
        stream.say({"type": "partial", "text": "what is"})
        stream.say({"type": "final", "final_kind": "utterance", "text": " what is this "})
        events = await collect(b)
        await b.close()
        return servers, b, stream, urls, events

    servers, b, stream, urls, events = asyncio.run(run())
    assert urls == ["wss://speech.test/v1/audio/transcriptions/stream?pcm=1&sr=16000"]
    # Every microphone chunk went to the stream at 16 kHz; no batch request.
    assert sum(len(x) for x in stream.sent if isinstance(x, bytes)) == len(loud(0.5) + quiet(1.0)) * 2 // 3
    b.stt.transcribe.assert_not_called()
    assert [e.text for e in events if e.kind == "transcript_in"] == ["what is this"]
    assert servers.chat_bodies[0]["messages"][-1] == {"role": "user", "content": "what is this"}
    assert json.loads(stream.sent[-1]) == {"type": "input_audio.end"} and stream.closed


def test_a_stream_that_cannot_read_pcm_falls_back_to_batch():
    async def run():
        stream = FakeStream("audio/webm;codecs=opus")
        b, _ = streaming(Servers([{"content": "Hi there, ready when you are."}]), stream)
        b.stt.transcribe = AsyncMock(return_value="hello")
        await b.connect("sys", [])
        for chunk in (quiet(0.5), loud(0.8), quiet(1.0)):
            for i in range(0, len(chunk), 4800):
                await b.send_audio(chunk[i : i + 4800], 24000)
        events = await collect(b)
        await b.close()
        return b, stream, events

    b, stream, events = asyncio.run(run())
    assert stream.closed and stream.sent == []
    b.stt.transcribe.assert_called_once()
    assert [e.text for e in events if e.kind == "transcript_in"] == ["hello"]


def test_the_stream_hears_silence_while_the_reply_plays():
    async def run():
        stream = FakeStream("audio/pcm;encoding=s16le;channels=1")
        b, _ = streaming(Servers(), stream)
        await b.connect("sys", [])
        b._playing_until = time.monotonic() + 10
        await b.send_audio(loud(0.1), 24000)
        await b.close()
        return stream

    stream = asyncio.run(run())
    audio = [x for x in stream.sent if isinstance(x, bytes)]
    assert len(audio) == 1 and audio[0] == bytes(len(audio[0]))


def test_a_silent_stream_falls_back_to_batch_and_its_late_final_is_dropped():
    async def run():
        servers = Servers([{"content": "Sure, here it is for you."}], [{"content": "Second answer for you."}])
        stream = FakeStream("audio/pcm;encoding=s16le;channels=1")
        b, _ = streaming(servers, stream)
        b.stream_grace_s = 0.2
        b.stt.transcribe = AsyncMock(return_value="from batch")
        await b.connect("sys", [])
        for chunk in (quiet(0.5), loud(0.8), quiet(1.0)):
            for i in range(0, len(chunk), 4800):
                await b.send_audio(chunk[i : i + 4800], 24000)
        first = await collect(b)
        stream.say({"type": "final", "final_kind": "utterance", "text": "late stream text"})
        stream.say({"type": "final", "final_kind": "utterance", "text": "next question"})
        second = await collect(b)
        await b.close()
        return b, first, second

    b, first, second = asyncio.run(run())
    b.stt.transcribe.assert_called_once()
    assert [e.text for e in first if e.kind == "transcript_in"] == ["from batch"]
    assert [e.text for e in second if e.kind == "transcript_in"] == ["next question"]


def test_a_partial_after_the_end_of_speech_answers_when_no_final_comes():
    async def run():
        servers = Servers([{"content": "It is a text editor."}], [{"content": "Yes, I can hear you."}])
        stream = FakeStream("audio/pcm;encoding=s16le;channels=1")
        b, _ = streaming(servers, stream)
        b.partial_after_s = 0.0
        b.final_wait_s = 0.0
        b.stt.transcribe = AsyncMock(return_value="unused")
        await b.connect("sys", [])
        # A partial from before the user stopped never counts.
        stream.say({"type": "partial", "text": "what is"})
        await asyncio.sleep(0.05)
        for chunk in (loud(0.8), quiet(1.0)):
            for i in range(0, len(chunk), 4800):
                await b.send_audio(chunk[i : i + 4800], 24000)
        await asyncio.sleep(0.2)
        stream.say({"type": "partial", "text": "what is this"})
        first = await collect(b)
        # The next partial re-transcribes the whole session, with other case
        # and punctuation: only the new words are a new question.
        await asyncio.sleep(1.0)  # the first reply's speech and the echo mute are over
        for chunk in (loud(0.8), quiet(1.0)):
            for i in range(0, len(chunk), 4800):
                await b.send_audio(chunk[i : i + 4800], 24000)
        stream.say({"type": "partial", "text": "What is this? Do you hear me?"})
        second = await collect(b)
        stream.say({"type": "final", "final_kind": "utterance", "text": "What is this? Do you hear me?"})
        await asyncio.sleep(0.1)
        await b.close()
        return b, servers, first, second

    b, servers, first, second = asyncio.run(run())
    b.stt.transcribe.assert_not_called()
    assert [e.text for e in first if e.kind == "transcript_in"] == ["what is this"]
    assert [e.text for e in second if e.kind == "transcript_in"] == ["Do you hear me?"]
    assert len(servers.chat_bodies) == 2


def test_a_prompt_final_wins_over_the_partial():
    async def run():
        servers = Servers([{"content": "It is a text editor."}])
        stream = FakeStream("audio/pcm;encoding=s16le;channels=1")
        b, _ = streaming(servers, stream)
        b.partial_after_s = 0.0
        b.final_wait_s = 0.5
        b.stt.transcribe = AsyncMock(return_value="unused")
        await b.connect("sys", [])
        for chunk in (loud(0.8), quiet(1.0)):
            for i in range(0, len(chunk), 4800):
                await b.send_audio(chunk[i : i + 4800], 24000)
        stream.say({"type": "partial", "text": "what is these"})
        await asyncio.sleep(0.1)
        stream.say({"type": "final", "final_kind": "utterance", "text": "What is this?"})
        events = await collect(b)
        await b.close()
        return b, events

    b, events = asyncio.run(run())
    b.stt.transcribe.assert_not_called()
    assert [e.text for e in events if e.kind == "transcript_in"] == ["What is this?"]


def test_the_agents_own_words_from_the_speakers_are_not_the_user():
    async def run():
        servers = Servers([{"content": "Closing it now for you."}])
        stream = FakeStream("audio/pcm;encoding=s16le;channels=1")
        b, _ = streaming(servers, stream)
        b.stt.transcribe = AsyncMock(return_value="unused")
        await b.connect("sys", [])
        b._said("Why did the text editor go to therapy? It had too many unresolved issues.")
        b._said("Want me to close it or clear it out?")
        b._said("One moment.")
        b._heard_at = time.monotonic()  # heard right as the microphone opened
        stream.say({"type": "final", "final_kind": "utterance", "text": "issues."})
        stream.say({"type": "final", "final_kind": "utterance", "text": "One moment"})
        # Words from the middle of a reply are the user answering it.
        stream.say({"type": "final", "final_kind": "utterance", "text": "Close it."})
        events = await collect(b)
        await b.close()
        return events

    events = asyncio.run(run())
    assert [e.text for e in events if e.kind == "transcript_in"] == ["Close it."]


def test_the_agents_last_words_said_later_are_the_user():
    b = VoiceStudioBackend(chat_base_url="https://chat.test/v1", speech_base_url="https://speech.test/v1")
    b._said("Want me to close it or clear it out?")
    b._heard_at = time.monotonic() + ECHO_START_S + 1.0  # well after the microphone opened
    assert not b._is_echo("Clear it out.")
    b._heard_at = time.monotonic()
    assert b._is_echo("Clear it out.")


def test_the_microphone_stays_muted_a_moment_after_playback():
    b = VoiceStudioBackend(chat_base_url="https://chat.test/v1", speech_base_url="https://speech.test/v1")
    b._playing_until = time.monotonic() - 0.3
    assert b.playing()
    b._playing_until = time.monotonic() - 1.0
    assert not b.playing()


def test_every_reply_uses_the_same_voice_profile():
    async def run(voices, **kw):
        servers = Servers()
        servers.voices = voices
        b = backend(servers, **kw)
        await b.connect("sys", [])
        await b._ack_task
        await b.close()
        return b.voice, servers.speech_voices

    aliases = [{"voice_id": "alloy", "type": "openai_alias"}]
    profile = {"voice_id": "demo0001", "type": "profile", "language": "English"}
    assert asyncio.run(run([*aliases, profile])) == ("demo0001", ["demo0001"])
    # No profile on the server: its default.
    assert asyncio.run(run(aliases)) == ("default", ["default"])
    # A voice the user chose is kept.
    assert asyncio.run(run([profile], voice="nova")) == ("nova", ["nova"])
