"""Contrato HTTP do servidor (rota da OpenAI, formato verbose_json), com um modelo falso."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server  # noqa: E402


class FakeWhisperModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language=None, vad_filter=False):
        self.calls.append({"audio": audio, "language": language, "vad_filter": vad_filter})
        segments = (SimpleNamespace(start=s, end=e, text=t) for s, e, t in [
            (0.0, 3.5, " Bom dia. "), (4.0, 9.25, " O sistema precisa emitir notas."),
        ])
        return segments, SimpleNamespace(language="pt", duration=9.25)


@pytest.fixture()
def ctx(monkeypatch):
    model, decoded = FakeWhisperModel(), []

    def fake_decode(path):
        decoded.append((path, path.read_bytes()))
        return "pcm"

    monkeypatch.setattr(server, "decode_audio", fake_decode)
    monkeypatch.setattr(server, "get_model", lambda: model)
    return SimpleNamespace(model=model, decoded=decoded, client=TestClient(server.app))


def post_audio(client, **fields):
    data = {"model": server.MODEL_NAME, "response_format": "verbose_json", **fields}
    return client.post("/v1/audio/transcriptions", data=data, files={"file": ("reuniao.m4a", b"bytes-do-audio")})


def test_transcription_returns_verbose_json_segments(ctx):
    response = post_audio(ctx.client, language="pt")
    assert response.status_code == 200
    body = response.json()
    assert [(s["start"], s["end"], s["text"]) for s in body["segments"]] == [
        (0.0, 3.5, "Bom dia."), (4.0, 9.25, "O sistema precisa emitir notas."),
    ]
    assert body["language"] == "pt" and body["duration"] == 9.25
    assert body["text"] == "Bom dia. O sistema precisa emitir notas."
    assert ctx.model.calls[0]["language"] == "pt" and ctx.model.calls[0]["vad_filter"] is True


def test_audio_is_received_and_temporary_file_removed(ctx):
    post_audio(ctx.client)
    path, content = ctx.decoded[0]
    assert content == b"bytes-do-audio" and path.suffix == ".m4a" and not path.exists()
    assert ctx.model.calls[0]["language"] is None


def test_models_lists_the_loaded_model(ctx):
    ids = [m["id"] for m in ctx.client.get("/v1/models").json()["data"]]
    assert ids == [server.MODEL_NAME]


@pytest.mark.parametrize("fields, status", [
    ({"model": "outro-modelo"}, 404),
    ({"response_format": "json"}, 400),
])
def test_invalid_requests_are_rejected_without_transcribing(ctx, fields, status):
    assert post_audio(ctx.client, **fields).status_code == status
    assert ctx.model.calls == []


def test_transcription_failure_returns_500(ctx, monkeypatch):
    def broken(path):
        raise RuntimeError("áudio corrompido")

    monkeypatch.setattr(server, "decode_audio", broken)
    response = post_audio(ctx.client)
    assert response.status_code == 500 and "áudio corrompido" in response.json()["detail"]
