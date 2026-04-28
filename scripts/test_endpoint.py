#!/usr/bin/env python3
import argparse
import base64
from datetime import datetime
import json
import os
from pathlib import Path
import re

import requests


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def safe_stem(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._-")
    return stem or "audio"


def write_outputs(output_dir: Path, source_name: str, endpoint: str, payload: dict) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_name = f"{safe_stem(Path(source_name))}-{timestamp}"
    json_path = output_dir / f"{base_name}.json"
    text_path = output_dir / f"{base_name}.txt"

    document = {
        "source": source_name,
        "endpoint": endpoint,
        "created_at": datetime.now().astimezone().isoformat(),
        "response": payload,
    }
    json_path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    text_path.write_text(payload.get("text", "").strip() + "\n", encoding="utf-8")
    return json_path, text_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the deployed Darija ASR endpoint.")
    parser.add_argument("--url", required=True, help="Base Modal URL, for example https://...modal.run")
    parser.add_argument("--audio", required=True, help="Path to a WAV, MP3, M4A, or other ffmpeg-readable audio file")
    parser.add_argument("--api-key", default=None, help="API key. Defaults to DARIJA_ASR_API_KEY from .env/environment")
    parser.add_argument("--output-dir", default="output", help="Directory for saved JSON and text outputs")
    parser.add_argument("--timeout", type=int, default=900, help="Request timeout in seconds")
    args = parser.parse_args()

    load_env(Path(".env"))

    api_key = args.api_key or os.environ.get("DARIJA_ASR_API_KEY")
    if not api_key:
        raise SystemExit("Missing API key. Set DARIJA_ASR_API_KEY in .env or pass --api-key.")
    audio_path = Path(args.audio)
    if not audio_path.exists():
        raise SystemExit(f"Audio file not found: {audio_path}")

    audio_base64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    endpoint = args.url.rstrip("/") + "/transcribe"
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"filename": audio_path.name, "audio_base64": audio_base64},
        timeout=args.timeout,
    )

    print(f"POST {endpoint}")
    print(f"HTTP {response.status_code}")
    try:
        payload = response.json()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    except ValueError:
        print(response.text)
        response.raise_for_status()
        raise SystemExit("Response was not JSON; no output file written.")
    response.raise_for_status()
    json_path, text_path = write_outputs(Path(args.output_dir), str(audio_path), endpoint, payload)
    print(f"Wrote JSON: {json_path}")
    print(f"Wrote text: {text_path}")


if __name__ == "__main__":
    main()
