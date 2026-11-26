"""Servidor HTTP mínimo do faster-whisper, para rodar numa máquina com GPU (ex.: l200).

É o equivalente ao `ollama serve` para a transcrição: carrega um modelo e expõe a rota
`POST /v1/audio/transcriptions` no contrato da OpenAI, usada pelo `RemoteTranscriber` do ReqScriba.
Não guarda nada: o áudio recebido vai para um arquivo temporário apagado ao fim de cada pedido.
É autônomo (não importa o pacote `app`); veja o passo a passo em README.md.

    uvicorn server:app --host 127.0.0.1 --port 9000
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

logging.basicConfig(level=os.environ.get("ASR_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("asr_server")

MODEL_NAME = os.environ.get("ASR_MODEL", "large-v3")
DEVICE = os.environ.get("ASR_DEVICE", "cuda")
COMPUTE_TYPE = os.environ.get("ASR_COMPUTE_TYPE", "float16")
SAMPLING_RATE = 16000

app = FastAPI(title="ReqScriba ASR", version="1.0")
_model: Any = None
_lock = threading.Lock()  # uma transcrição por vez: evita disputar a memória da GPU


def decode_audio(path: Path, sampling_rate: int = SAMPLING_RATE):
    """Decodifica em float32 mono 16 kHz com PyAV.

    Cópia de `app/integrations/transcriber.py` (decisão D13 do ReqScriba): o decodificador do
    faster-whisper 1.2.x passa `metadata_errors` para `av.open`, argumento removido no PyAV recente.
    """
    import av
    import numpy as np

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sampling_rate)
    chunks = []
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(audio=0):
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
        chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        logger.info("Carregando modelo '%s' (%s/%s)", MODEL_NAME, DEVICE, COMPUTE_TYPE)
        _model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE_TYPE)
    return _model


@app.get("/v1/models")
def list_models() -> Dict[str, Any]:
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "carregado": _model is not None}]}


@app.post("/v1/audio/transcriptions")
def transcribe(
    file: UploadFile = File(...),
    model: str = Form(MODEL_NAME),
    language: Optional[str] = Form(None),
    response_format: str = Form("verbose_json"),
) -> Dict[str, Any]:
    if model != MODEL_NAME:
        raise HTTPException(404, f"Modelo '{model}' não carregado; este servidor usa '{MODEL_NAME}'.")
    if response_format != "verbose_json":
        raise HTTPException(400, "Só o response_format 'verbose_json' é suportado.")
    suffix = Path(file.filename or "").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        while chunk := file.file.read(1024 * 1024):
            tmp.write(chunk)
        tmp_path = Path(tmp.name)
    started = time.perf_counter()
    try:
        audio = decode_audio(tmp_path)
        with _lock:
            segments_iter, info = get_model().transcribe(audio, language=language or None, vad_filter=True)
            segments = [
                {"id": i, "start": s.start, "end": s.end, "text": s.text.strip()}
                for i, s in enumerate(segments_iter)
            ]
    except Exception as exc:  # áudio inválido, falta de memória na GPU, etc.
        logger.exception("Falha ao transcrever")
        raise HTTPException(500, f"Falha ao transcrever: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    logger.info("Transcrição em %.1fs (%d segmentos)", time.perf_counter() - started, len(segments))
    return {
        "task": "transcribe",
        "language": getattr(info, "language", None),
        "duration": getattr(info, "duration", None),
        "text": " ".join(s["text"] for s in segments if s["text"]),
        "segments": segments,
    }
