"""Tests for persistent experiment-manager worker state."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

import statistical_wake_sleep.gui.jobs as jobs
from statistical_wake_sleep.gui.jobs import JobManager


def test_list_jobs_marks_dead_worker_as_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = JobManager(tmp_path)
    monkeypatch.setattr(jobs, "_pid_is_running", lambda _: False)
    manager._write_job(
        {
            "job_id": "dead-worker",
            "mode": "train",
            "status": "running",
            "created_at": "2026-01-01T00:00:00+00:00",
            "pid": 987654,
            "finished_at": None,
        }
    )

    listed = manager.list_jobs()

    assert len(listed) == 1
    assert listed[0]["status"] == "interrupted"
    assert listed[0]["finished_at"] is not None


def test_active_worker_prevents_starting_second_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = JobManager(tmp_path)
    monkeypatch.setattr(jobs, "_pid_is_running", lambda _: True)
    manager._write_job(
        {
            "job_id": "active-worker",
            "mode": "train",
            "status": "running",
            "created_at": "2026-01-01T00:00:00+00:00",
            "pid": os.getpid(),
            "finished_at": None,
        }
    )
    checkpoint = tmp_path / "existing.pt"
    checkpoint.write_bytes(b"placeholder")

    with pytest.raises(RuntimeError, match="Another worker is already active"):
        manager.start_generation(checkpoint)


def test_resume_requires_an_existing_training_checkpoint(tmp_path: Path) -> None:
    manager = JobManager(tmp_path)
    config_path = tmp_path / "experiment.json"
    config_path.write_text(
        """
        {
          "schema_version": 1,
          "settings": {"dataset": "MNIST"},
          "options": {"epochs": 5},
          "checkpoint_root": "checkpoints"
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="Cannot resume"):
        manager.start_training(config_path, resume=True)


def test_generation_rejects_a_missing_checkpoint(tmp_path: Path) -> None:
    manager = JobManager(tmp_path)

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        manager.start_generation(tmp_path / "missing.pt")



def test_worker_command_uses_unbuffered_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = JobManager(tmp_path)
    captured: dict[str, object] = {}

    class DummyProcess:
        pid = 12345

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return DummyProcess()

    monkeypatch.setattr(jobs.subprocess, "Popen", fake_popen)

    manager._start_worker(
        mode="train",
        arguments=[],
        run_dir=tmp_path / "run",
    )

    command = captured["command"]
    assert command[:3] == [sys.executable, "-u", "-m"]
    assert captured["kwargs"]["stdout"] is not None
