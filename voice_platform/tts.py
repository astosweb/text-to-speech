from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Optional

import torch

from voice_platform.transformers_compat import apply_transformers_compat

apply_transformers_compat()
from TTS.api import TTS
from TTS.config import load_config
from TTS.tts.models import setup_model as setup_tts_model
from TTS.utils.synthesizer import Synthesizer

from voice_platform.audio import (
    apply_post_processing,
    audio_format,
    concat_wav_chunks,
    finalize_output,
    shift_pitch,
)
from voice_platform.config import SAMPLES_DIR, settings
from voice_platform.device import configure_torch
from voice_platform.finetune import get_job, list_models
from voice_platform.models_catalog import XTTS_MODEL_ID, XTTS_SPEC

DEFAULT_SPEAKER = SAMPLES_DIR / "reference.wav"
DEFAULT_SPEAKER_URL = (
    "https://huggingface.co/coqui/XTTS-v2/resolve/v2.0.2/samples/en_sample.wav"
)

# XTTS inference defaults (override finetune config; rep=5 causes suffix hallucinations in Turkish).
XTTS_INFERENCE_DEFAULTS = {
    "temperature": 0.75,
    "top_p": 0.85,
    "repetition_penalty": 10.0,
    "top_k": 50,
    "length_penalty": 1.0,
}


def normalize_text(text: str, language: str) -> str:
    if language != "tr":
        return text
    text = unicodedata.normalize("NFC", text)
    return (
        text.replace("İ", "i")
        .replace("I", "ı")
        .replace("Ö", "ö")
        .replace("Ü", "ü")
    )


def split_text_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def ensure_default_speaker() -> Path:
    if DEFAULT_SPEAKER.is_file():
        return DEFAULT_SPEAKER

    import urllib.request

    DEFAULT_SPEAKER.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DEFAULT_SPEAKER_URL, DEFAULT_SPEAKER)
    return DEFAULT_SPEAKER


class TextToSpeech:
    """XTTS v2 text-to-speech engine."""

    def __init__(
        self,
        device: str | None = None,
        *,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        vocab_path: str | Path | None = None,
        finetune_id: str | None = None,
    ):
        self.finetune_id = finetune_id
        self.device = configure_torch(device or settings.device)
        self.model_path = Path(model_path) if model_path else None
        self.config_path = Path(config_path) if config_path else None
        self.vocab_path = Path(vocab_path) if vocab_path else None
        self.default_speaker_ref: Optional[str] = None
        self._tts: TTS | None = None
        self.spec = XTTS_SPEC

        if finetune_id:
            job = get_job(finetune_id)
            if not job or not job.checkpoint_path or not job.config_path:
                raise FileNotFoundError(f"Fine-tuned model not found: {finetune_id}")
            self.model_id = f"finetune:{finetune_id}"
            self.model_path = Path(job.checkpoint_path)
            self.config_path = Path(job.config_path)
            self.vocab_path = Path(job.vocab_path) if job.vocab_path else None
            self.default_speaker_ref = job.speaker_ref
        else:
            self.model_id = XTTS_MODEL_ID

    def _load_xtts_checkpoint(
        self,
        checkpoint_path: Path,
        config_path: Path,
        vocab_path: Path,
    ) -> TTS:
        synthesizer = Synthesizer(use_cuda=self.device == "cuda")
        config = load_config(str(config_path))
        synthesizer.tts_config = config
        synthesizer.output_sample_rate = config.audio["sample_rate"]
        synthesizer.tts_model = setup_tts_model(config)
        synthesizer.tts_model.load_checkpoint(
            config,
            checkpoint_path=str(checkpoint_path),
            vocab_path=str(vocab_path),
            use_deepspeed=False,
        )
        synthesizer.tts_model.to(self.device)

        tts = TTS(progress_bar=False)
        tts.synthesizer = synthesizer
        return tts

    @property
    def tts(self) -> TTS:
        if self._tts is None:
            if self.model_path and self.config_path:
                if self.model_path.is_file():
                    vocab = self.vocab_path or self.model_path.parent / "vocab.json"
                    if not vocab.is_file():
                        raise FileNotFoundError(f"XTTS vocab not found: {vocab}")
                    self._tts = self._load_xtts_checkpoint(
                        self.model_path,
                        self.config_path,
                        vocab,
                    )
                else:
                    self._tts = TTS(
                        model_path=str(self.model_path),
                        config_path=str(self.config_path),
                        progress_bar=False,
                    ).to(self.device)
            else:
                self._tts = TTS(settings.xtts_model, progress_bar=False).to(self.device)
            if self.device == "mps":
                torch.mps.empty_cache()
        return self._tts

    def warmup(self) -> None:
        _ = self.tts

    @staticmethod
    def list_finetuned_models() -> list[dict]:
        return list_models()

    def _resolve_speaker(self, speaker_wav: str | Path | None) -> Path:
        if speaker_wav:
            path = Path(speaker_wav)
            if not path.is_file():
                raise FileNotFoundError(f"Speaker reference not found: {path}")
            return path

        if self.default_speaker_ref and Path(self.default_speaker_ref).is_file():
            return Path(self.default_speaker_ref)

        return ensure_default_speaker()

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        language: str | None = None,
        speaker_wav: str | Path | None = None,
        speed: float | None = None,
        pitch: float | None = None,
        volume: float | None = None,
        split_sentences: bool = True,
        sentence_pause_ms: int | None = None,
        trim_silence: bool = False,
        normalize: bool = False,
        fade_ms: int | None = None,
        denoise: bool = False,
        mp3_bitrate: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        top_k: int | None = None,
        length_penalty: float | None = None,
    ) -> Path:
        lang = language or self.spec.default_language
        if lang not in self.spec.languages:
            raise ValueError(
                f"Language '{lang}' not supported. "
                f"Choose from: {', '.join(self.spec.languages)}"
            )

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        fmt = audio_format(output) if output.suffix else settings.audio_format
        wav_path = output.with_suffix(".wav") if fmt != "wav" else output

        text = normalize_text(text, lang)

        # TTS.api swallows `speed`, so pass inference kwargs to the synthesizer
        # directly (they flow through Xtts.synthesize -> inference()).
        # Always set defaults so finetune config values (e.g. repetition_penalty=5)
        # do not cause trailing-sound artifacts on Turkish suffixes.
        inference_kwargs = dict(XTTS_INFERENCE_DEFAULTS)
        if speed is not None and speed != 1.0:
            inference_kwargs["speed"] = max(0.5, min(2.0, float(speed)))
        if temperature is not None:
            inference_kwargs["temperature"] = max(0.05, min(1.5, float(temperature)))
        if top_p is not None:
            inference_kwargs["top_p"] = max(0.05, min(1.0, float(top_p)))
        if repetition_penalty is not None:
            inference_kwargs["repetition_penalty"] = max(1.0, min(20.0, float(repetition_penalty)))
        if top_k is not None:
            inference_kwargs["top_k"] = max(0, min(100, int(top_k)))
        if length_penalty is not None:
            inference_kwargs["length_penalty"] = max(0.5, min(2.0, float(length_penalty)))

        speaker = str(self._resolve_speaker(speaker_wav))
        pause_ms = max(0, min(2000, int(sentence_pause_ms or 0)))
        use_split = split_sentences and pause_ms == 0
        sentences = split_text_sentences(text) if pause_ms > 0 else []

        with torch.inference_mode():
            if pause_ms > 0 and len(sentences) > 1:
                chunks: list = []
                for sentence in sentences:
                    chunks.append(
                        self.tts.synthesizer.tts(
                            text=sentence,
                            speaker_name=None,
                            language_name=lang,
                            speaker_wav=speaker,
                            split_sentences=False,
                            **inference_kwargs,
                        )
                    )
                sr = self.tts.synthesizer.output_sample_rate
                wav = concat_wav_chunks(chunks, sr, pause_ms)
            else:
                wav = self.tts.synthesizer.tts(
                    text=text,
                    speaker_name=None,
                    language_name=lang,
                    speaker_wav=speaker,
                    split_sentences=use_split,
                    **inference_kwargs,
                )
            self.tts.synthesizer.save_wav(wav=wav, path=str(wav_path))

        if pitch is not None and pitch != 0:
            shift_pitch(wav_path, max(-12.0, min(12.0, float(pitch))))

        vol = 1.0 if volume is None else max(0.25, min(2.0, float(volume)))
        fade = max(0, min(500, int(fade_ms or 0)))
        if vol != 1.0 or trim_silence or normalize or fade > 0 or denoise:
            apply_post_processing(
                wav_path,
                volume=vol,
                trim_silence=trim_silence,
                normalize=normalize,
                fade_ms=fade,
                denoise=denoise,
            )

        bitrate = 128 if mp3_bitrate is None else max(64, min(320, int(mp3_bitrate)))
        return finalize_output(wav_path, output, fmt, mp3_bitrate=bitrate)
