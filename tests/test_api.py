"""HTTP and WebSocket surface. Requires model weights."""

from __future__ import annotations

import json
import wave

import pytest

pytestmark = pytest.mark.model


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["engine"]["ready"] is True


def test_voice_catalog(client):
    body = client.get("/v1/voices").json()
    assert len(body["voices"]) > 40
    assert body["default"] in {v["id"] for v in body["voices"]}
    assert all({"id", "name", "gender", "locale"} <= v.keys() for v in body["voices"])


def test_english_only_filter(client):
    body = client.get("/v1/voices?english_only=true").json()
    assert all(v["locale"].startswith("en") for v in body["voices"])


def test_emotion_catalog(client):
    body = client.get("/v1/emotions").json()
    names = {e["name"] for e in body["emotions"]}
    assert {"neutral", "warm", "excited", "whisper"} <= names
    assert any(c["name"] == "laugh" for c in body["cues"])
    assert body["aliases"]["cheerful"] == "happy"


def test_speech_returns_playable_wav(client, tmp_path):
    res = client.post("/v1/speech", json={"text": "Testing one two three."})
    assert res.status_code == 200
    assert res.headers["content-type"] == "audio/wav"

    path = tmp_path / "out.wav"
    path.write_bytes(res.content)
    with wave.open(str(path)) as fh:
        assert fh.getnchannels() == 1
        assert fh.getframerate() == 24000
        assert fh.getsampwidth() == 2
        assert fh.getnframes() > 12000


def test_speech_reports_metrics_in_headers(client):
    res = client.post("/v1/speech", json={"text": "Measure me."})
    assert float(res.headers["X-Audio-Duration"]) > 0.3
    assert float(res.headers["X-Realtime-Factor"]) > 0
    assert res.headers["X-Sample-Rate"] == "24000"


def test_pcm_format_is_raw_and_even_length(client):
    res = client.post("/v1/speech", json={"text": "Raw audio.", "format": "pcm"})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("audio/L16")
    assert len(res.content) % 2 == 0
    assert not res.content.startswith(b"RIFF")


def test_mp3_format(client):
    res = client.post("/v1/speech", json={"text": "Compressed audio.", "format": "mp3"})
    if res.status_code == 503:
        pytest.skip("lameenc not installed")
    assert res.headers["content-type"] == "audio/mpeg"
    assert len(res.content) > 500


def test_markup_is_accepted(client):
    res = client.post("/v1/speech", json={
        "text": "[breath] Well. <happy>Good news.</happy> [laugh]",
        "emotion": "warm",
    })
    assert res.status_code == 200
    assert float(res.headers["X-Audio-Duration"]) > 1.5


@pytest.mark.parametrize("payload,status", [
    ({"text": ""}, 400),
    ({"text": "   "}, 400),
    ({"text": "hi", "voice": "does_not_exist"}, 400),
    ({"text": "a" * 20000}, 413),
    ({"text": "hi", "format": "flac"}, 422),
    ({"text": "hi", "speed": 9.0}, 422),
    ({"text": "hi", "pitch": -99}, 422),
    ({}, 422),
])
def test_invalid_requests_are_rejected(client, payload, status):
    assert client.post("/v1/speech", json=payload).status_code == status


def test_stream_endpoint_returns_audio(client):
    with client.stream("POST", "/v1/speech/stream",
                       json={"text": "One. Two. Three.", "format": "pcm"}) as res:
        assert res.status_code == 200
        body = b"".join(res.iter_bytes())
    assert len(body) > 20000


def test_stream_wav_starts_with_a_header(client):
    with client.stream("POST", "/v1/speech/stream",
                       json={"text": "Header check.", "format": "wav"}) as res:
        body = b"".join(res.iter_bytes())
    assert body.startswith(b"RIFF")
    assert b"WAVE" in body[:16]


def test_realtime_handshake(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["sample_rate"] == 24000
        assert ready["format"] == "pcm_s16le"


def test_realtime_speak_returns_metadata_then_audio(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "speak", "text": "Hello from the socket."})

        meta = None
        audio = 0
        for _ in range(20):
            message = ws.receive()
            if message.get("text"):
                payload = json.loads(message["text"])
                if payload["type"] == "chunk":
                    meta = payload
                elif payload["type"] == "flushed":
                    break
            elif message.get("bytes"):
                audio += len(message["bytes"])

        assert meta is not None and meta["kind"] == "speech"
        assert audio > 10000


def test_realtime_append_flushes_on_sentence_end(client):
    """Text should be spoken as sentences complete, not held until the end."""
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "append", "text": "This is a complete sentence here. "})
        ws.send_json({"type": "append", "text": "Still typing the next one"})

        for _ in range(20):
            message = ws.receive()
            if message.get("text"):
                payload = json.loads(message["text"])
                if payload["type"] == "chunk":
                    assert "complete sentence" in payload["text"]
                    return
        pytest.fail("no chunk emitted after a completed sentence")


def test_realtime_configure(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "configure", "voice": "am_puck", "emotion": "excited"})
        reply = ws.receive_json()
        assert reply["type"] == "configured"
        assert reply["voice"] == "am_puck"
        assert reply["emotion"] == "excited"


def test_realtime_unknown_voice_keeps_previous(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "configure", "voice": "nonexistent_voice"})
        assert ws.receive_json()["voice"] != "nonexistent_voice"


def test_realtime_cancel(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "cancel"})
        for _ in range(10):
            message = ws.receive()
            if message.get("text"):
                if json.loads(message["text"])["type"] == "cancelled":
                    return
        pytest.fail("cancel was not acknowledged")


def test_realtime_ping(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_realtime_rejects_malformed_frames(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_text("this is not json")
        assert ws.receive_json()["type"] == "error"


def test_realtime_unknown_message_type(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "nonsense"})
        assert ws.receive_json()["type"] == "error"


def test_cors_headers_present(client):
    res = client.options("/v1/voices", headers={
        "Origin": "https://example.com",
        "Access-Control-Request-Method": "GET",
    })
    assert res.headers.get("access-control-allow-origin") is not None
