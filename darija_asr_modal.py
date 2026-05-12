import base64
import binascii
import os
import subprocess
import tempfile
import time
from typing import Any

import modal
from pydantic import BaseModel, Field


APP_NAME = "darija-asr-modal"
BASE_MODEL = "openai/whisper-large-v3-turbo"
LORA_MODEL = "anaszil/whisper-large-v3-turbo-darija"
CACHE_DIR = "/model-cache"
API_KEY_ENV = "DARIJA_ASR_API_KEY"
MAX_AUDIO_BYTES = 50 * 1024 * 1024


def download_models() -> None:
    """Download model assets into the Modal image at build time."""
    from huggingface_hub import snapshot_download
    from transformers import WhisperProcessor

    os.makedirs(CACHE_DIR, exist_ok=True)
    snapshot_download(BASE_MODEL, cache_dir=CACHE_DIR)
    snapshot_download(LORA_MODEL, cache_dir=CACHE_DIR)
    WhisperProcessor.from_pretrained(
        BASE_MODEL,
        language="Arabic",
        task="transcribe",
        cache_dir=CACHE_DIR,
    )


model_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .pip_install(
        "torch==2.5.1",
        "transformers==4.48.3",
        "peft==0.14.0",
        "accelerate==1.3.0",
        "soundfile==0.12.1",
        "librosa==0.10.2.post1",
        "sentencepiece==0.2.0",
        "fastapi==0.115.8",
        "pydantic==2.10.6",
        "huggingface_hub[hf_transfer]==0.28.1",
    )
    .run_function(download_models)
)

web_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "fastapi==0.115.8",
    "pydantic==2.10.6",
)

app = modal.App(APP_NAME)
secrets = [modal.Secret.from_dotenv()]


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=1)
    filename: str = Field(default="audio.wav", max_length=255)
    api_key: str | None = Field(
        default=None,
        description="Optional fallback; prefer Authorization: Bearer <key>.",
    )


class TranscribeResponse(BaseModel):
    text: str
    model: str
    base_model: str
    filename: str
    audio_bytes: int
    duration_seconds: float


def _decode_audio_base64(audio_base64: str) -> bytes:
    value = audio_base64.strip()
    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    value = "".join(value.split())
    try:
        audio_bytes = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 audio") from exc
    if not audio_bytes:
        raise ValueError("Decoded audio is empty")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError(f"Audio exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit")
    return audio_bytes


def _safe_audio_suffix(filename: str) -> str:
    suffix = os.path.splitext(filename)[1].lower()
    if not suffix or len(suffix) > 12 or not suffix.startswith("."):
        return ".wav"
    return suffix


def _normalize_audio_for_asr(input_path: str) -> str:
    """Convert uploaded audio into a stable format for the Whisper pipeline."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as normalized_audio:
        normalized_path = normalized_audio.name

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        input_path,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        normalized_path,
    ]

    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        try:
            os.remove(normalized_path)
        except FileNotFoundError:
            pass

        detail = (exc.stderr or exc.stdout or "ffmpeg could not decode audio").strip()
        raise ValueError(
            f"Audio could not be decoded or normalized: {detail[:500]}"
        ) from exc

    return normalized_path


@app.cls(
    image=model_image,
    gpu="L4",
    timeout=300,
    startup_timeout=900,
    scaledown_window=60,
)
class DarijaASR:
    @modal.enter()
    def load_model(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import (
            WhisperForConditionalGeneration,
            WhisperProcessor,
            pipeline,
        )

        self._torch = torch
        self._device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        base = WhisperForConditionalGeneration.from_pretrained(
            BASE_MODEL,
            cache_dir=CACHE_DIR,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        model = PeftModel.from_pretrained(
            base,
            LORA_MODEL,
            cache_dir=CACHE_DIR,
        )
        model.eval()

        self.processor = WhisperProcessor.from_pretrained(
            BASE_MODEL,
            language="Arabic",
            task="transcribe",
            cache_dir=CACHE_DIR,
        )
        self.asr = pipeline(
            task="automatic-speech-recognition",
            model=model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            chunk_length_s=30,
            torch_dtype=dtype,
            device=self._device,
            generate_kwargs={"language": "arabic", "task": "transcribe"},
        )

    def _transcribe_bytes(self, audio_bytes: bytes, filename: str) -> dict[str, Any]:
        suffix = _safe_audio_suffix(filename)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_path = temp_audio.name

        started = time.perf_counter()
        normalized_path = None
        try:
            normalized_path = _normalize_audio_for_asr(temp_path)
            output = self.asr(normalized_path)
            return {
                "text": output.get("text", "").strip(),
                "model": LORA_MODEL,
                "base_model": BASE_MODEL,
                "filename": filename,
                "audio_bytes": len(audio_bytes),
                "duration_seconds": round(time.perf_counter() - started, 3),
            }
        finally:
            try:
                os.remove(temp_path)
            except FileNotFoundError:
                pass
            if normalized_path:
                try:
                    os.remove(normalized_path)
                except FileNotFoundError:
                    pass

    @modal.method()
    def transcribe_file(self, audio_bytes: bytes, filename: str = "audio.wav") -> dict[str, Any]:
        return self._transcribe_bytes(audio_bytes, filename)


def _authorize_request(authorization: str | None, payload_api_key: str | None) -> None:
    from fastapi import HTTPException

    expected = os.environ.get(API_KEY_ENV)
    if not expected:
        raise HTTPException(
            status_code=500,
            detail=f"Server is missing {API_KEY_ENV}",
        )

    supplied = payload_api_key
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token:
            supplied = token

    if supplied != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.function(image=web_image, timeout=300, secrets=secrets)
@modal.asgi_app(label="transcribe")
def web():
    from fastapi import FastAPI, Header, HTTPException

    api = FastAPI(
        title="Darija ASR",
        version="0.1.0",
        description="Moroccan Darija speech-to-text using a Whisper Large v3 Turbo LoRA adapter.",
    )

    @api.get("/healthz")
    def healthz() -> dict[str, str]:
        return {
            "status": "ok",
            "model": LORA_MODEL,
            "base_model": BASE_MODEL,
        }

    @api.get("/transcribe/healthz")
    def transcribe_healthz() -> dict[str, str]:
        return healthz()

    @api.post("/transcribe", response_model=TranscribeResponse)
    def transcribe(
        payload: TranscribeRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _authorize_request(authorization, payload.api_key)
        try:
            audio_bytes = _decode_audio_base64(payload.audio_base64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            return DarijaASR().transcribe_file.remote(audio_bytes, payload.filename)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/", response_model=TranscribeResponse)
    def transcribe_root(
        payload: TranscribeRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return transcribe(payload, authorization)

    return api


@app.local_entrypoint()
def main() -> None:
    print("Darija ASR Modal app is defined.")
    print("For a temporary endpoint, run: modal serve darija_asr_modal.py")
    print("For a persistent endpoint, run: modal deploy darija_asr_modal.py")
