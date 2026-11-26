#!/bin/bash
# Sobe o servidor de transcrição em segundo plano, só em 127.0.0.1 (acesso pelo túnel SSH).
# Uso: ./start.sh            (modelo padrão large-v3)
#      ASR_MODEL=large-v3-turbo CUDA_VISIBLE_DEVICES=1 ./start.sh
set -e
cd "$(dirname "$0")"

SITE=$(.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
# Bibliotecas CUDA instaladas pelo pip (nvidia-cublas-cu12, nvidia-cudnn-cu12), sem root
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
export ASR_MODEL="${ASR_MODEL:-large-v3}"
PORT="${ASR_PORT:-9000}"
LOG="${ASR_LOG:-$HOME/asr.log}"

if pgrep -u "$USER" -f "uvicorn server:app" > /dev/null; then
    echo "o servidor já está rodando (pare com: pkill -u \$USER -f 'uvicorn server:app')"
    exit 1
fi

nohup .venv/bin/uvicorn server:app --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
echo "servidor ASR iniciado em 127.0.0.1:$PORT com o modelo $ASR_MODEL (log em $LOG)"
