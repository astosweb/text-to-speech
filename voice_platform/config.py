from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
SAMPLES_DIR = ROOT / "samples"
FINETUNE_DIR = ROOT / "models" / "finetune"

# Ensure Homebrew binaries (espeak-ng) are on PATH when launched from IDE
for _brew_bin in ("/opt/homebrew/bin", "/usr/local/bin"):
    if Path(_brew_bin).is_dir() and _brew_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{_brew_bin}:{os.environ.get('PATH', '')}"

from voice_platform.models_catalog import XTTS_MODEL_NAME

load_dotenv(ROOT / ".env")

WHISPER_MODEL = "base"
FINETUNE_WHISPER_MODEL = "large-v3"

from voice_platform.device import configure_torch


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    xtts_model: str = XTTS_MODEL_NAME
    whisper_model: str = WHISPER_MODEL
    finetune_whisper_model: str = FINETUNE_WHISPER_MODEL
    device: Optional[str] = None
    preload_tts: bool = True
    output_dir: Path = OUTPUT_DIR
    samples_dir: Path = SAMPLES_DIR
    audio_format: str = "mp3"


settings = Settings()

if os.getenv("COQUI_TOS_AGREED") == "1":
    os.environ["COQUI_TOS_AGREED"] = "1"

configure_torch(settings.device)

OUTPUT_DIR.mkdir(exist_ok=True)
SAMPLES_DIR.mkdir(exist_ok=True)
FINETUNE_DIR.mkdir(parents=True, exist_ok=True)
