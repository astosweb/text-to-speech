from __future__ import annotations

import gc
import json
import os
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional

from voice_platform.config import FINETUNE_DIR, settings


class JobStatus(str, Enum):
    PENDING = "pending"
    PREPARING = "preparing"
    TRAINING = "training"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class FinetuneJob:
    id: str
    name: str
    language: str
    status: JobStatus = JobStatus.PENDING
    message: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    train_csv: Optional[str] = None
    eval_csv: Optional[str] = None
    checkpoint_path: Optional[str] = None
    config_path: Optional[str] = None
    vocab_path: Optional[str] = None
    speaker_ref: Optional[str] = None
    audio_seconds: Optional[float] = None
    epochs: int = 10
    batch_size: int = 2
    grad_accum: int = 4

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        return data


_jobs: dict[str, FinetuneJob] = {}
_lock = threading.Lock()


def _job_dir(job_id: str) -> Path:
    return FINETUNE_DIR / job_id


def _save_meta(job: FinetuneJob) -> None:
    path = _job_dir(job.id) / "job.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job.to_dict(), indent=2))


def _load_job(job_id: str) -> Optional[FinetuneJob]:
    path = _job_dir(job_id) / "job.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    data["status"] = JobStatus(data["status"])
    return FinetuneJob(**data)


def create_job(
    name: str,
    language: str,
    *,
    epochs: int = 10,
    batch_size: int = 2,
    grad_accum: int = 4,
) -> FinetuneJob:
    job_id = uuid.uuid4().hex[:12]
    job = FinetuneJob(
        id=job_id,
        name=name,
        language=language,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
    )
    with _lock:
        _jobs[job_id] = job
    _job_dir(job_id).mkdir(parents=True, exist_ok=True)
    _save_meta(job)
    return job


def get_job(job_id: str) -> Optional[FinetuneJob]:
    with _lock:
        if job_id in _jobs:
            return _jobs[job_id]
    return _load_job(job_id)


def list_jobs() -> list[FinetuneJob]:
    jobs: dict[str, FinetuneJob] = {}
    with _lock:
        jobs.update(_jobs)
    if FINETUNE_DIR.is_dir():
        for path in FINETUNE_DIR.iterdir():
            if path.is_dir():
                loaded = _load_job(path.name)
                if loaded:
                    jobs[loaded.id] = loaded
    return sorted(jobs.values(), key=lambda j: j.created_at, reverse=True)


def list_models() -> list[dict]:
    models = []
    for job in list_jobs():
        if job.status != JobStatus.COMPLETED or not job.checkpoint_path:
            continue
        models.append(
            {
                "id": job.id,
                "name": job.name,
                "language": job.language,
                "checkpoint_path": job.checkpoint_path,
                "config_path": job.config_path,
                "vocab_path": job.vocab_path,
                "speaker_ref": job.speaker_ref,
            }
        )
    return models


def _update(job: FinetuneJob, **kwargs) -> FinetuneJob:
    for key, value in kwargs.items():
        setattr(job, key, value)
    with _lock:
        _jobs[job.id] = job
    _save_meta(job)
    return job


def _run_training(job: FinetuneJob, train_csv: Path, eval_csv: Path) -> None:
    from voice_platform.transformers_compat import apply_transformers_compat

    apply_transformers_compat()
    from TTS.demos.xtts_ft_demo.utils.gpt_train import train_gpt

    output_path = str(_job_dir(job.id))
    max_audio_length = int(11 * 22050)

    config_path, _, vocab_path, exp_path, speaker_ref = train_gpt(
        job.language,
        job.epochs,
        job.batch_size,
        job.grad_accum,
        str(train_csv),
        str(eval_csv),
        output_path=output_path,
        max_audio_length=max_audio_length,
    )

    shutil.copy2(config_path, exp_path)
    shutil.copy2(vocab_path, exp_path)

    checkpoint = Path(exp_path) / "best_model.pth"
    dataset_dir = _job_dir(job.id) / "dataset"
    speaker_path = Path(speaker_ref)
    if not speaker_path.is_file():
        speaker_path = dataset_dir / speaker_ref

    _update(
        job,
        status=JobStatus.COMPLETED,
        message="Training complete",
        checkpoint_path=str(checkpoint),
        config_path=str(Path(exp_path) / "config.json"),
        vocab_path=str(Path(exp_path) / "vocab.json"),
        speaker_ref=str(speaker_path) if speaker_path.is_file() else str(speaker_ref),
    )


def prepare_and_train(
    job: FinetuneJob,
    audio_paths: list[Path],
    *,
    whisper_model: Optional[str] = None,
) -> None:
    try:
        from voice_platform.dataset import prepare_dataset

        _update(job, status=JobStatus.PREPARING, message="Building dataset…")
        dataset_dir = _job_dir(job.id) / "dataset"
        train_csv, eval_csv, total_seconds = prepare_dataset(
            audio_paths,
            language=job.language,
            out_path=dataset_dir,
            whisper_model=whisper_model or settings.finetune_whisper_model,
        )
        _update(
            job,
            train_csv=str(train_csv),
            eval_csv=str(eval_csv),
            audio_seconds=total_seconds,
            status=JobStatus.TRAINING,
            message="Training GPT encoder…",
        )
        _run_training(job, train_csv, eval_csv)
    except Exception as exc:
        _update(job, status=JobStatus.FAILED, message=str(exc))


def start_job(
    job: FinetuneJob,
    audio_paths: list[Path],
    *,
    whisper_model: Optional[str] = None,
) -> None:
    thread = threading.Thread(
        target=prepare_and_train,
        args=(job, audio_paths),
        kwargs={"whisper_model": whisper_model},
        daemon=True,
    )
    thread.start()


def run_training_blocking(job: FinetuneJob, train_csv: Path, eval_csv: Path) -> FinetuneJob:
    try:
        _update(job, status=JobStatus.TRAINING, message="Training GPT encoder…")
        _run_training(job, train_csv, eval_csv)
    except Exception as exc:
        _update(job, status=JobStatus.FAILED, message=str(exc))
        raise
    return get_job(job.id) or job


def train_existing_dataset(job: FinetuneJob, train_csv: Path, eval_csv: Path) -> None:
    def _run() -> None:
        try:
            _update(job, status=JobStatus.TRAINING, message="Training GPT encoder…")
            _run_training(job, train_csv, eval_csv)
        except Exception as exc:
            _update(job, status=JobStatus.FAILED, message=str(exc))

    threading.Thread(target=_run, daemon=True).start()
