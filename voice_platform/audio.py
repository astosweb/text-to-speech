from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import lameenc
import librosa
import numpy as np
import torch
import torchaudio

MIME_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "webm": "audio/webm",
}


def audio_format(path: str | Path) -> str:
    return Path(path).suffix.lstrip(".").lower() or "wav"


def mime_type(path: str | Path) -> str:
    fmt = audio_format(path)
    return MIME_TYPES.get(fmt, "application/octet-stream")


def wav_to_mp3(wav_path: Path, mp3_path: Path, *, bitrate: int = 128) -> Path:
    wav, sr = torchaudio.load(str(wav_path))
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    samples = (
        wav.squeeze().numpy() * 32767
    ).clip(-32768, 32767).astype(np.int16)

    encoder = lameenc.Encoder()
    encoder.set_in_sample_rate(int(sr))
    encoder.set_bit_rate(bitrate)
    encoder.set_channels(1)
    mp3_data = encoder.encode(samples.tobytes()) + encoder.flush()

    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    mp3_path.write_bytes(mp3_data)
    return mp3_path


def shift_pitch(wav_path: Path, semitones: float) -> Path:
    """Shift pitch in semitones (negative = deeper/thicker, positive = higher/thinner)."""
    if not semitones:
        return wav_path

    wav, sr = torchaudio.load(str(wav_path))
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)

    shifted = librosa.effects.pitch_shift(wav.squeeze().numpy(), sr=sr, n_steps=semitones)
    torchaudio.save(str(wav_path), torch.from_numpy(shifted).unsqueeze(0), sr)
    return wav_path


def _load_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    wav, sr = torchaudio.load(str(wav_path))
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav.squeeze().numpy(), int(sr)


def reduce_noise(y: np.ndarray, sr: int, *, strength: float = 0.75) -> np.ndarray:
    """Reduce background noise with spectral gating."""
    strength = max(0.0, min(1.0, float(strength)))
    if strength <= 0 or y.size == 0:
        return y

    n_fft = 2048
    hop = 512
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    mag, phase = np.abs(stft), np.angle(stft)

    n_frames = mag.shape[1]
    n_est = max(1, min(n_frames // 3, int(0.4 * sr / hop)))
    quiet = np.argsort(np.mean(mag, axis=0))[:n_est]
    noise_mag = np.median(mag[:, quiet], axis=1, keepdims=True)

    mask = 1.0 - strength * np.clip(noise_mag / (mag + 1e-8), 0, 1)
    mask = np.clip(mask, 1.0 - strength, 1.0)
    cleaned = librosa.istft(mag * mask * np.exp(1j * phase), hop_length=hop, length=len(y))
    return cleaned.astype(np.float32)


def denoise_file(path: Path, *, strength: float = 0.75) -> Path:
    """Denoise an audio file in place (rewrites as WAV if needed)."""
    y, sr = librosa.load(str(path), sr=None, mono=True)
    y = reduce_noise(y, sr, strength=strength)
    out = path if path.suffix.lower() == ".wav" else path.with_suffix(".wav")
    torchaudio.save(str(out), torch.from_numpy(y).unsqueeze(0), sr)
    if out != path:
        path.unlink(missing_ok=True)
    return out


def apply_post_processing(
    wav_path: Path,
    *,
    volume: float = 1.0,
    trim_silence: bool = False,
    normalize: bool = False,
    fade_ms: int = 0,
    denoise: bool = False,
    denoise_strength: float = 0.75,
) -> Path:
    y, sr = _load_mono(wav_path)

    if denoise:
        y = reduce_noise(y, sr, strength=denoise_strength)

    if trim_silence:
        y, _ = librosa.effects.trim(y, top_db=30)

    if volume != 1.0:
        y = np.clip(y * volume, -1.0, 1.0)

    if normalize:
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 0:
            y = y * (0.95 / peak)

    if fade_ms > 0:
        n = min(len(y) // 2, int(sr * fade_ms / 1000))
        if n > 0:
            y[:n] *= np.linspace(0, 1, n)
            y[-n:] *= np.linspace(1, 0, n)

    torchaudio.save(str(wav_path), torch.from_numpy(y).unsqueeze(0), sr)
    return wav_path


def concat_wav_chunks(chunks: list[np.ndarray], sr: int, pause_ms: int) -> np.ndarray:
    arrays = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks if chunk is not None]
    arrays = [chunk for chunk in arrays if chunk.size]
    if not arrays:
        return np.array([], dtype=np.float32)
    if pause_ms <= 0 or len(arrays) == 1:
        return np.concatenate(arrays)
    silence = np.zeros(int(sr * pause_ms / 1000), dtype=np.float32)
    parts = [arrays[0]]
    for chunk in arrays[1:]:
        parts.extend([silence, chunk])
    return np.concatenate(parts)


def mp3_to_wav(src: Path, dst: Path | None = None, *, sample_rate: int | None = None) -> Path:
    """Decode MP3 (or other formats librosa supports) to WAV."""
    if audio_format(src) != "mp3":
        raise ValueError(f"Expected an MP3 file, got .{audio_format(src)}")

    target = dst or src.with_suffix(".wav")
    target.parent.mkdir(parents=True, exist_ok=True)

    y, sr = librosa.load(str(src), sr=sample_rate, mono=True)
    torchaudio.save(str(target), torch.from_numpy(y).unsqueeze(0), int(sr))
    return target


def convert_audio(src: Path, dst: Path, *, mp3_bitrate: int = 128) -> Path:
    """Convert audio; mp3 via lameenc, other formats via ffmpeg if available."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fmt = audio_format(dst)

    if src.resolve() == dst.resolve():
        return dst
    if fmt == "wav":
        shutil.copy2(src, dst)
        return dst
    if fmt == "mp3":
        return wav_to_mp3(src, dst.with_suffix(".mp3"), bitrate=mp3_bitrate)

    cmd = ["ffmpeg", "-y", "-i", str(src), str(dst)]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst


def finalize_output(
    wav_path: Path,
    output_path: Path,
    fmt: str,
    *,
    mp3_bitrate: int = 128,
) -> Path:
    """Convert XTTS wav output to the requested format."""
    output = Path(output_path)
    target = output if output.suffix else output.with_suffix(f".{fmt}")

    if fmt == "wav":
        if wav_path.resolve() != target.resolve():
            shutil.move(str(wav_path), str(target))
        return target

    result = convert_audio(wav_path, target.with_suffix(f".{fmt}"), mp3_bitrate=mp3_bitrate)
    if wav_path.exists() and wav_path.resolve() != result.resolve():
        wav_path.unlink(missing_ok=True)
    return result
