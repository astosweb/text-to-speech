from __future__ import annotations

from pathlib import Path

from faster_whisper import WhisperModel

from voice_platform.config import settings
from voice_platform.device import get_device


def _whisper_device(device: str) -> tuple[str, str]:
    if device == "cuda":
        return "cuda", "float16"
    if device == "mps":
        return "cpu", "int8"
    return "cpu", "int8"


class SpeechToText:
    """Whisper-based speech-to-text transcription."""

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
    ):
        self.model_size = model_size or settings.whisper_model
        resolved = get_device(device or settings.device)
        whisper_device, compute_type = _whisper_device(resolved)
        self.device = whisper_device
        self._model = WhisperModel(
            self.model_size,
            device=whisper_device,
            compute_type=compute_type,
        )

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str | None = None,
    ) -> dict:
        segments, info = self._model.transcribe(
            str(audio_path),
            language=language,
            beam_size=5,
            vad_filter=True,
        )

        text_parts: list[str] = []
        segment_list: list[dict] = []
        for segment in segments:
            text_parts.append(segment.text.strip())
            segment_list.append(
                {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                }
            )

        return {
            "text": " ".join(text_parts).strip(),
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "segments": segment_list,
        }
