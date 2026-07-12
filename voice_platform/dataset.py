from __future__ import annotations

import gc
import os
from pathlib import Path

import pandas
import torch
import torchaudio
from faster_whisper import WhisperModel
from tqdm import tqdm

from voice_platform.config import settings
from voice_platform.stt import _whisper_device

AUDIO_TYPES = (".wav", ".mp3", ".flac")

_LANGUAGE_PROMPTS = {
    "tr": "Kanımızın ve kan damarlarımızın kırmızı olduğunu biliyoruz.",
}


def _list_audios(base_path: Path) -> list[Path]:
    files: list[Path] = []
    for path in base_path.rglob("*"):
        if path.suffix.lower() in AUDIO_TYPES:
            files.append(path)
    return sorted(files)


def _load_whisper(model_name: str) -> WhisperModel:
    whisper_device, compute_type = _whisper_device(settings.device or "cpu")
    return WhisperModel(model_name, device=whisper_device, compute_type=compute_type)


def _transcribe_clip(
    asr: WhisperModel,
    clip_path: Path,
    *,
    language: str,
) -> str:
    segments, _ = asr.transcribe(
        str(clip_path),
        language=language,
        beam_size=5,
        vad_filter=False,
        initial_prompt=_LANGUAGE_PROMPTS.get(language),
    )
    text = "".join(segment.text for segment in segments).strip()
    from voice_platform.transformers_compat import apply_transformers_compat

    apply_transformers_compat()
    from TTS.tts.layers.xtts.tokenizer import multilingual_cleaners

    return multilingual_cleaners(text, language)


def _write_metadata_csvs(
    metadata: dict[str, list],
    out: Path,
    *,
    eval_percentage: float,
) -> tuple[Path, Path]:
    df = pandas.DataFrame(metadata).sample(frac=1)
    num_val = max(1, int(len(df) * eval_percentage))
    df_eval = df[:num_val].sort_values("audio_file")
    df_train = df[num_val:].sort_values("audio_file")

    train_csv = out / "metadata_train.csv"
    eval_csv = out / "metadata_eval.csv"
    df_train.to_csv(train_csv, sep="|", index=False)
    df_eval.to_csv(eval_csv, sep="|", index=False)
    return train_csv, eval_csv


def prepare_dataset(
    audio_paths: list[str | Path],
    *,
    language: str = "en",
    out_path: str | Path,
    whisper_model: str | None = None,
    eval_percentage: float = 0.15,
    speaker_name: str = "speaker",
    min_total_seconds: float = 120.0,
) -> tuple[Path, Path, float]:
    """Transcribe and slice audio into an XTTS fine-tuning dataset."""
    out = Path(out_path)
    out.mkdir(parents=True, exist_ok=True)
    (out / "wavs").mkdir(exist_ok=True)

    model_name = whisper_model or settings.finetune_whisper_model
    segment_asr = _load_whisper(settings.whisper_model)

    metadata: dict[str, list] = {"audio_file": [], "text": [], "speaker_name": []}
    audio_total_size = 0.0
    buffer = 0.2
    clip_paths: list[Path] = []

    for audio_path in tqdm(audio_paths, desc="Preparing dataset"):
        audio_path = Path(audio_path)
        wav, sr = torchaudio.load(str(audio_path))
        if wav.size(0) != 1:
            wav = torch.mean(wav, dim=0, keepdim=True)
        wav = wav.squeeze()
        audio_total_size += wav.size(-1) / sr

        segments, _ = segment_asr.transcribe(
            str(audio_path),
            word_timestamps=True,
            language=language,
            beam_size=5,
            vad_filter=True,
            initial_prompt=_LANGUAGE_PROMPTS.get(language),
        )
        words_list = [word for segment in segments for word in segment.words]

        sentence_start = None
        first_word = True
        clip_idx = 0

        for word_idx, word in enumerate(words_list):
            if first_word:
                sentence_start = word.start
                if word_idx == 0:
                    sentence_start = max(sentence_start - buffer, 0)
                else:
                    previous_word_end = words_list[word_idx - 1].end
                    sentence_start = max(
                        sentence_start - buffer, (previous_word_end + sentence_start) / 2
                    )
                first_word = False

            if not word.word or word.word[-1] not in "!?.":  # noqa: PLR1714
                continue

            audio_file = f"wavs/{audio_path.stem}_{clip_idx:08d}.wav"
            clip_idx += 1
            first_word = True

            if word_idx + 1 < len(words_list):
                next_word_start = words_list[word_idx + 1].start
            else:
                next_word_start = (wav.shape[0] - 1) / sr

            word_end = min((word.end + next_word_start) / 2, word.end + buffer)
            clip = wav[int(sr * sentence_start) : int(sr * word_end)].unsqueeze(0)
            if clip.size(-1) < sr / 3:
                continue

            abs_path = out / audio_file
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            torchaudio.save(str(abs_path), clip, sr)
            metadata["audio_file"].append(audio_file)
            metadata["text"].append("")
            metadata["speaker_name"].append(speaker_name)
            clip_paths.append(abs_path)

    del segment_asr
    gc.collect()

    if not metadata["audio_file"]:
        raise ValueError("No training clips were created. Check audio quality and language.")

    clip_asr = _load_whisper(model_name)
    for idx, clip_path in enumerate(tqdm(clip_paths, desc="Transcribing clips")):
        metadata["text"][idx] = _transcribe_clip(clip_asr, clip_path, language=language)

    del clip_asr
    gc.collect()

    if audio_total_size < min_total_seconds:
        raise ValueError(
            f"Need at least {min_total_seconds:.0f}s of audio, got {audio_total_size:.1f}s"
        )

    train_csv, eval_csv = _write_metadata_csvs(metadata, out, eval_percentage=eval_percentage)

    return train_csv, eval_csv, audio_total_size


def retranscribe_dataset(
    dataset_dir: str | Path,
    *,
    language: str,
    whisper_model: str | None = None,
) -> tuple[Path, Path]:
    """Re-transcribe existing wav clips and refresh metadata CSVs."""
    out = Path(dataset_dir)
    wav_dir = out / "wavs"
    train_csv = out / "metadata_train.csv"
    eval_csv = out / "metadata_eval.csv"
    if not wav_dir.is_dir():
        raise FileNotFoundError(f"Missing wavs directory: {wav_dir}")

    model_name = whisper_model or settings.finetune_whisper_model
    asr = _load_whisper(model_name)

    text_by_file: dict[str, str] = {}
    for wav_path in tqdm(sorted(wav_dir.glob("*.wav")), desc="Retranscribing clips"):
        audio_file = f"wavs/{wav_path.name}"
        text_by_file[audio_file] = _transcribe_clip(asr, wav_path, language=language)

    def _refresh(csv_path: Path) -> None:
        if not csv_path.is_file():
            return
        df = pandas.read_csv(csv_path, sep="|")
        df["text"] = df["audio_file"].map(text_by_file)
        if df["text"].isna().any():
            missing = df.loc[df["text"].isna(), "audio_file"].tolist()
            raise ValueError(f"Missing transcriptions for: {missing}")
        df.to_csv(csv_path, sep="|", index=False)

    _refresh(train_csv)
    _refresh(eval_csv)

    del asr
    gc.collect()

    return train_csv, eval_csv
