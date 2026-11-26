# req-scriba-asr

Servidor HTTP mínimo do [faster-whisper](https://github.com/SYSTRAN/faster-whisper) para rodar um modelo grande do Whisper (padrão `large-v3`) na GPU de um servidor Linux com usuário comum, sem `sudo`. É o equivalente ao `ollama serve` para a transcrição: o [ReqScriba](../req-scriba) o acessa pelo mesmo túnel SSH do Ollama.

O servidor só hospeda o modelo. O ReqScriba (API, banco, índice, uploads) continua na máquina local: a cada transcrição, ele envia o áudio e recebe os segmentos com tempos. O servidor não guarda nada; o áudio fica num arquivo temporário apagado ao fim de cada pedido.

```
ReqScriba (local) ──▶ localhost:11435 ══túnel══▶ servidor 127.0.0.1:11434  (Ollama)
                  ──▶ localhost:9001  ══túnel══▶ servidor 127.0.0.1:9000   (este servidor)
```

| Arquivo | Para quê |
|---|---|
| `server.py` | o servidor (FastAPI + faster-whisper) |
| `requirements.txt` | dependências do servidor, incluindo as bibliotecas CUDA via pip |
| `start.sh` | sobe o servidor em segundo plano com o `LD_LIBRARY_PATH` certo |
| `tests/`, `requirements-dev.txt` | testes do contrato HTTP com um modelo falso (sem GPU) |

## API

Contrato da OpenAI, o mesmo que o `RemoteTranscriber` do ReqScriba usa:

- `POST /v1/audio/transcriptions` (multipart): `file`, `model`, `language` (opcional, ex.: `pt`) e `response_format=verbose_json`. Devolve `{task, language, duration, text, segments: [{id, start, end, text}]}`. Modelo diferente do carregado → `404`; outro formato → `400`; falha ao transcrever → `500`.
- `GET /v1/models`: lista o modelo carregado.

Variáveis: `ASR_MODEL` (padrão `large-v3`), `ASR_DEVICE` (`cuda`), `ASR_COMPUTE_TYPE` (`float16`), `ASR_LOG_LEVEL` (`INFO`); no `start.sh`, também `ASR_PORT` (`9000`) e `ASR_LOG` (`~/asr.log`). Uma transcrição roda por vez, para não disputar a memória da GPU, e o modelo é carregado na primeira transcrição.

## 1. Conferir a máquina

```bash
nvidia-smi                       # deve listar as GPUs e a memória livre
python3 --version                # 3.8 ou mais recente
python3 -m venv --help > /dev/null && echo "venv ok"
git --version
```

O `large-v3` em `float16` usa cerca de 4 GB de VRAM. Confira no `nvidia-smi`, com o Scout carregado, se sobra esse espaço em alguma GPU.

Sem o módulo `venv` (comum quando falta o pacote `python3-venv` e não há root), use o [uv](https://docs.astral.sh/uv/), que roda no espaço do usuário. Baixe o binário da página de releases (`uv-x86_64-unknown-linux-gnu.tar.gz`), extraia em `~/.local/bin` e, no passo 3, troque os comandos por `uv venv .venv` e `uv pip install -r requirements.txt`.

## 2. Baixar o repositório (no servidor)

```bash
git clone <url-deste-repositorio> ~/asr
cd ~/asr
```

Se o repositório for privado, use um token de acesso ou uma chave SSH de deploy só de leitura. Para atualizar depois: `cd ~/asr && git pull`.

## 3. Criar o ambiente e instalar

```bash
cd ~/asr
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
chmod +x start.sh
```

As bibliotecas CUDA (cuBLAS e cuDNN) vêm do pip, dentro do venv; o driver da NVIDIA já instalado na máquina basta. O `start.sh` aponta o `LD_LIBRARY_PATH` para elas.

## 4. Subir o servidor

```bash
~/asr/start.sh
sleep 3
curl -s http://127.0.0.1:9000/v1/models
```

A resposta lista o modelo, por exemplo `{"object":"list","data":[{"id":"large-v3",...,"carregado":false}]}`. Como no Ollama, o servidor escuta só em `127.0.0.1` e não fica exposto na rede.

Na primeira transcrição, o modelo também é baixado do Hugging Face para `~/.cache/huggingface` (cerca de 3 GB). Se o servidor não tiver acesso à internet, baixe o modelo em outra máquina (`Systran/faster-whisper-large-v3`), copie a pasta e suba com `ASR_MODEL=/caminho/da/pasta ~/asr/start.sh`. Nesse caso, use o mesmo valor em `REQSCRIBA_WHISPER_MODEL`.

## 5. Testar uma transcrição (no servidor)

```bash
curl -s http://127.0.0.1:9000/v1/audio/transcriptions \
  -F file=@teste.mp3 -F model=large-v3 -F language=pt -F response_format=verbose_json | head -c 500
```

A primeira chamada demora mais por causa do carregamento. Em `~/asr.log` aparecem `Carregando modelo` e o tempo de cada transcrição.

## 6. Abrir o túnel (na máquina local)

Um `-L` a mais no comando do túnel do Ollama:

```bash
ssh -N -L 11435:127.0.0.1:11434 -L 9001:127.0.0.1:9000 l200
```

## 7. Configurar o ReqScriba (`.env` local)

```bash
REQSCRIBA_TRANSCRIPTION_PROVIDER=openai_compatible
REQSCRIBA_TRANSCRIPTION_BASE_URL=http://localhost:9001/v1
REQSCRIBA_WHISPER_MODEL=large-v3        # o mesmo ASR_MODEL do servidor
REQSCRIBA_TRANSCRIPTION_LANGUAGE=pt
```

Reinicie a API e confira em `GET http://localhost:8000/api/v1/health`: `componentes.transcricao.status` deve ser `ok`. Se aparecer `indisponivel`, o túnel ou o servidor não está no ar; se aparecer `modelos_ausentes`, o nome em `REQSCRIBA_WHISPER_MODEL` não é o do servidor. Para voltar à transcrição local, basta `REQSCRIBA_TRANSCRIPTION_PROVIDER=faster_whisper`.

## Operação do dia a dia (no servidor)

| Tarefa | Comando |
|---|---|
| Ver se está rodando | `pgrep -u $USER -af "uvicorn server:app"` |
| Ver o log | `tail -f ~/asr.log` |
| Ver uso das GPUs | `nvidia-smi` |
| Parar | `pkill -u $USER -f "uvicorn server:app"` |
| Subir de novo | `~/asr/start.sh` |
| Usar uma GPU específica | `CUDA_VISIBLE_DEVICES=1 ~/asr/start.sh` |
| Trocar de modelo | parar, depois `ASR_MODEL=large-v3-turbo ~/asr/start.sh` (e ajustar `REQSCRIBA_WHISPER_MODEL`) |
| Atualizar | `cd ~/asr && git pull && .venv/bin/pip install -r requirements.txt`, depois parar e subir |
| Remover | `rm -rf ~/asr ~/asr.log` (e, se quiser, os modelos em `~/.cache/huggingface`) |

Se a máquina reiniciar, o servidor não volta sozinho, assim como o Ollama: rode `~/asr/start.sh`.

## Testes (em qualquer máquina, sem GPU)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

No Windows: `.venv\Scripts\python.exe -m pytest -q`.

## Problemas comuns

- **`libcudnn_ops.so.9` ou `libcublas.so.12` não encontrada:** o servidor foi iniciado sem o `LD_LIBRARY_PATH` do `start.sh`. Suba sempre pelo script.
- **`start.sh: /bin/bash^M: bad interpreter`:** o arquivo foi salvo com quebras de linha do Windows. O `.gitattributes` evita isso no clone; se acontecer, rode `sed -i 's/\r$//' start.sh`.
- **`CUDA out of memory`:** a GPU está cheia (o Scout ocupa muito). Use outra GPU (`CUDA_VISIBLE_DEVICES`), o `large-v3-turbo` ou `ASR_COMPUTE_TYPE=int8_float16`.
- **A transcrição de áudios longos estoura o tempo:** aumente `REQSCRIBA_TRANSCRIPTION_TIMEOUT` no ReqScriba (segundos; padrão 1800).
- **Excluir o áudio no ReqScriba durante a transcrição:** o servidor termina o trabalho, e o ReqScriba descarta o resultado ao receber a resposta.
