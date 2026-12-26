"""Offline coverage for streamed TTS audio assembly."""

from unittest.mock import patch

from ash import voice


def fake_communicate(chunks, calls=None, fail=False):
    class Communicate:
        def __init__(self, text, selected_voice):
            if calls is not None:
                calls.append((text, selected_voice))

        async def stream(self):
            for chunk in chunks:
                yield chunk
            if fail:
                raise RuntimeError("synthetic stream failure")

    return Communicate


def test_streamed_audio_preserves_bytes_order_and_ignores_metadata():
    chunks = [
        {"type": "WordBoundary"},
        {"type": "audio", "data": b"\x00\xff"},
        {"type": "audio", "data": b""},
        {"type": "SentenceBoundary"},
        {"type": "audio", "data": b"\x80\x01"},
    ]
    calls = []
    with patch.object(voice.edge_tts, "Communicate", fake_communicate(chunks, calls)):
        result = voice.synthesize("**hello**", "fake-voice")
    assert type(result) is bytes
    assert result == b"\x00\xff\x80\x01"
    assert calls == [("hello", "fake-voice")]


def test_long_stream_preserves_every_chunk():
    chunks = [{"type": "audio", "data": i.to_bytes(4, "little") * 1024} for i in range(64)]
    with patch.object(voice.edge_tts, "Communicate", fake_communicate(chunks)):
        assert voice.synthesize("fixture") == b"".join(chunk["data"] for chunk in chunks)


def test_no_audio_returns_none():
    with patch.object(voice.edge_tts, "Communicate", fake_communicate([{"type": "WordBoundary"}])):
        assert voice.synthesize("fixture") is None


def test_failed_stream_does_not_return_partial_audio():
    chunks = [{"type": "audio", "data": b"partial"}]
    with patch.object(voice.edge_tts, "Communicate", fake_communicate(chunks, fail=True)):
        assert voice.synthesize("fixture") is None


def test_timeout_returns_none():
    with patch.object(voice.edge_tts, "Communicate", fake_communicate([])):
        assert voice.synthesize("fixture", timeout=0) is None
