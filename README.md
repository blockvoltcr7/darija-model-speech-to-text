# Darija ASR on Modal

Deploy a serverless Moroccan Darija speech-to-text API on [Modal](https://modal.com) using a Whisper Large v3 Turbo base model and a Darija LoRA adapter.

The deployed service exposes:

```text
POST /transcribe
```

Request body:

```json
{
  "filename": "sample.m4a",
  "audio_base64": "..."
}
```

Response body:

```json
{
  "text": "دارجة مكتوبة بالعربية",
  "model": "anaszil/whisper-large-v3-turbo-darija",
  "base_model": "openai/whisper-large-v3-turbo",
  "filename": "sample.m4a",
  "audio_bytes": 123456,
  "duration_seconds": 2.345
}
```

## Model

- Base model: [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo)
- Darija LoRA adapter: [`anaszil/whisper-large-v3-turbo-darija`](https://huggingface.co/anaszil/whisper-large-v3-turbo-darija)
- Runtime: Modal serverless GPU, default `L4`
- Supported audio formats: WAV, MP3, M4A, OGG, and other formats supported by `ffmpeg`

The Darija adapter model card lists the adapter as MIT licensed and reports WER around 24.88% and CER around 8.28% on its evaluation set. Review the upstream model cards before using this in production.

## Prerequisites

Install:

- Python `3.11+`
- [`uv`](https://docs.astral.sh/uv/)
- A [Modal](https://modal.com) account

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Authenticate Modal:

```bash
uv run modal setup
```

## Setup

Clone the repository and install local tooling:

```bash
git clone <your-repo-url>
cd darija-model-speech-to-text
uv sync
```

Create your local environment file:

```bash
cp .env.example .env
```

Generate a test API key and put it in `.env`:

```bash
python - <<'PY'
import secrets
print(secrets.token_urlsafe(32))
PY
```

Your `.env` should contain:

```bash
DARIJA_ASR_API_KEY=replace-with-a-long-random-test-key
```

Do not commit `.env`.

## Local Validation

Check that the Modal app and test client import cleanly:

```bash
uv run python -m py_compile darija_asr_modal.py scripts/test_endpoint.py
uv run python scripts/test_endpoint.py --help
```

## Deploy

Deploy to Modal:

```bash
uv run modal deploy darija_asr_modal.py
```

The first deploy can take several minutes because Modal builds the image and downloads the Whisper base model plus the Darija LoRA adapter. Later deploys should be faster because Modal caches image layers.

Modal will print an endpoint similar to:

```text
https://<workspace>--transcribe.modal.run
```

Check the deployed service:

```bash
curl https://<workspace>--transcribe.modal.run/healthz
```

Expected response:

```json
{
  "status": "ok",
  "model": "anaszil/whisper-large-v3-turbo-darija",
  "base_model": "openai/whisper-large-v3-turbo"
}
```

## Test With Audio

Put local test audio files in:

```text
entry-point-audio-files/
```

This directory is ignored by git so private audio is not committed.

Run a transcription test:

```bash
uv run python scripts/test_endpoint.py \
  --url "https://<workspace>--transcribe.modal.run" \
  --audio entry-point-audio-files/sample.m4a
```

The test client reads `DARIJA_ASR_API_KEY` from `.env`, sends the audio as base64, prints the API response, and writes results to:

```text
output/
```

It creates:

- `<audio-name>-<timestamp>.json`: full response and metadata
- `<audio-name>-<timestamp>.txt`: transcript text only

Use a custom output directory:

```bash
uv run python scripts/test_endpoint.py \
  --url "https://<workspace>--transcribe.modal.run" \
  --audio entry-point-audio-files/sample.m4a \
  --output-dir output
```

## Curl Example

```bash
set -a
source .env
set +a

base64 -i entry-point-audio-files/sample.m4a -o sample.b64

curl -X POST "https://<workspace>--transcribe.modal.run/transcribe" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${DARIJA_ASR_API_KEY}" \
  -d "{\"filename\":\"sample.m4a\",\"audio_base64\":\"$(cat sample.b64)\"}"
```

## API Authentication

Requests should include:

```text
Authorization: Bearer <DARIJA_ASR_API_KEY>
```

For quick manual tests, the endpoint also accepts `api_key` in the JSON body, but the Authorization header is preferred.

The deployed Modal function reads `.env` through `modal.Secret.from_dotenv()`. Keep `.env` local and private.

## Cost And Scaling

The current deployment is configured for testing:

```python
gpu="L4"
timeout=300
startup_timeout=900
scaledown_window=60
```

Behavior:

- No traffic: GPU should scale to zero.
- Request arrives: Modal starts a GPU container and loads the model if cold.
- After the request: the GPU container can stay warm for about 60 seconds.
- No `min_containers` is configured, so the GPU is not intended to run permanently.

For production, tune `scaledown_window`, `timeout`, and GPU type based on latency and cost requirements.

## Audio Guidance

For first tests, use clear Darija clips around 10 to 30 seconds.

Then test:

- 1 to 2 minute clips
- noisy WhatsApp audio
- Darija mixed with French
- different Moroccan accents

Audio requests are capped at 50 MB by default in `darija_asr_modal.py`.

## Project Layout

```text
.
├── darija_asr_modal.py          # Modal app and ASR endpoint
├── scripts/test_endpoint.py     # Local API test client
├── entry-point-audio-files/     # Local audio inputs, ignored by git
├── output/                      # Local test outputs, ignored by git
├── pyproject.toml               # uv project metadata
├── uv.lock                      # Locked local dependencies
└── README.md
```

## Troubleshooting

If Modal auth fails:

```bash
uv run modal setup
```

If `.env` loading fails, ensure local dependencies are installed:

```bash
uv sync
```

If the first deploy is slow, that is usually the model download and image build. Re-running the deploy should reuse cached layers unless dependencies or image build steps changed.

If inference is too slow or runs out of memory, try changing the Modal GPU in `darija_asr_modal.py` from:

```python
gpu="L4"
```

to:

```python
gpu="A10G"
```

or:

```python
gpu="A100"
```

Expect higher cost for larger GPUs.
