"""Persistent subprocess management for training and checkpoint generation."""

from __future__ import annotations

import ctypes
import json
import math
import os
import signal
import subprocess
import sys
import uuid
from ctypes import wintypes
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from statistical_wake_sleep.experiment.config_io import load_experiment_config
from statistical_wake_sleep.experiment.paths import ExperimentPaths

_ACTIVE_STATES = {"queued", "running", "stopping"}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")
    temporary.replace(path)


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if handle:
            kernel32.CloseHandle(handle)
            return True
        return ctypes.get_last_error() == 5
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class JobManager:
    """Manage a single local GPU job and persist state independently of the UI."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        state_root: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.state_root = (
            Path(state_root).expanduser().resolve()
            if state_root is not None
            else self.project_root / ".ws_gui"
        )
        self.jobs_dir = self.state_root / "jobs"
        self.logs_dir = self.state_root / "logs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _job_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _read_job(self, path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
        if not isinstance(value, dict):
            raise ValueError(f"Invalid job state file: {path}")
        return value

    def _write_job(self, job: dict[str, Any]) -> None:
        _write_json_atomic(self._job_path(str(job["job_id"])), job)

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        for path in self.jobs_dir.glob("*.json"):
            try:
                job = self._read_job(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if job.get("status") in _ACTIVE_STATES:
                pid = job.get("pid")
                if isinstance(pid, int) and not _pid_is_running(pid):
                    job["status"] = (
                        "cancelled"
                        if job.get("status") == "stopping"
                        else "interrupted"
                    )
                    job["finished_at"] = _utc_now()
                    job["message"] = (
                        "Worker process ended before reporting a final state."
                    )
                    self._write_job(job)
            jobs.append(job)
        return sorted(
            jobs,
            key=lambda item: str(item.get("created_at", "")),
            reverse=True,
        )

    def get_job(self, job_id: str) -> dict[str, Any]:
        path = self._job_path(job_id)
        if not path.is_file():
            raise FileNotFoundError(f"Unknown GUI job: {job_id}")
        return self._read_job(path)

    def _ensure_no_active_job(self) -> None:
        active = [
            job for job in self.list_jobs()
            if job.get("status") in _ACTIVE_STATES
        ]
        if active:
            raise RuntimeError(
                "Another worker is already active: "
                f"{active[0].get('job_id')} ({active[0].get('status')})."
            )

    def _start_worker(
        self,
        *,
        mode: str,
        arguments: list[str],
        run_dir: Path,
        config_path: Path | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        self._ensure_no_active_job()
        job_id = uuid.uuid4().hex[:12]
        log_path = self.logs_dir / f"{job_id}.log"
        state_path = self._job_path(job_id)
        job: dict[str, Any] = {
            "job_id": job_id,
            "mode": mode,
            "status": "queued",
            "created_at": _utc_now(),
            "finished_at": None,
            "pid": None,
            "exit_code": None,
            "project_root": str(self.project_root),
            "run_dir": str(run_dir.resolve()),
            "config_path": str(config_path.resolve()) if config_path else None,
            "output_dir": str(output_dir.resolve()) if output_dir else None,
            "log_path": str(log_path.resolve()),
            "message": None,
        }
        self._write_job(job)
        command = [
            sys.executable,
            "-u",
            "-m",
            "statistical_wake_sleep.gui.worker",
            "--job-state",
            str(state_path.resolve()),
            "--project-root",
            str(self.project_root),
            "--mode",
            mode,
            *arguments,
        ]
        creation_flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        )
        try:
            with log_path.open("a", encoding="utf-8") as log_file:
                process = subprocess.Popen(
                    command,
                    cwd=self.project_root,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=creation_flags,
                    start_new_session=(os.name != "nt"),
                )
            job = self._read_job(state_path)
            if job.get("pid") is None:
                job["pid"] = process.pid
                self._write_job(job)
            return job
        except Exception as error:
            job["status"] = "failed"
            job["finished_at"] = _utc_now()
            job["message"] = f"Could not start worker: {error}"
            self._write_job(job)
            raise

    def start_training(
        self,
        config_path: str | Path,
        *,
        resume: bool = False,
    ) -> dict[str, Any]:
        path = Path(config_path).expanduser()
        if not path.is_absolute():
            path = self.project_root / path
        if not path.is_file():
            raise FileNotFoundError(f"Configuration not found: {path}")
        document = load_experiment_config(path, base_dir=self.project_root)
        paths = ExperimentPaths.create(
            document.options,
            document.settings,
            document.checkpoint_root,
        )
        run_dir = paths.checkpoint_dir.resolve()
        if resume:
            if not (paths.latest.is_file() or paths.warmup_latest.is_file()):
                raise FileNotFoundError(
                    "Cannot resume: no latest or warm-up checkpoint exists "
                    f"under {run_dir}."
                )
        elif any(checkpoint.is_file() for checkpoint in paths.checkpoint_files):
            raise FileExistsError(
                f"Run already contains checkpoints or history: {run_dir}. "
                "Use Resume or choose a new checkpoint root."
            )
        arguments = ["--config", str(path.resolve())]
        if resume:
            arguments.append("--resume")
        return self._start_worker(
            mode="train",
            arguments=arguments,
            run_dir=run_dir,
            config_path=path,
        )

    def start_generation(
        self,
        checkpoint_path: str | Path,
        *,
        num_images: int = 32,
        columns: int = 8,
        seed: int = 45,
        standard_deviation_scale: float = 1.0,
        device: str = "auto",
    ) -> dict[str, Any]:
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        if num_images <= 0 or columns <= 0 or seed < 0:
            raise ValueError("Invalid generation count, columns, or seed.")
        if (
            not math.isfinite(standard_deviation_scale)
            or standard_deviation_scale < 0
        ):
            raise ValueError(
                "standard_deviation_scale must be finite and nonnegative."
            )
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda.")
        output_dir = checkpoint.parent / "gui_generations"
        arguments = [
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output_dir),
            "--num-images",
            str(num_images),
            "--columns",
            str(columns),
            "--seed",
            str(seed),
            "--std-scale",
            str(standard_deviation_scale),
            "--device",
            device,
        ]
        return self._start_worker(
            mode="generate",
            arguments=arguments,
            run_dir=checkpoint.parent,
            output_dir=output_dir,
        )

    def stop_job(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job.get("status") not in _ACTIVE_STATES:
            return job
        pid = job.get("pid")
        if not isinstance(pid, int):
            raise RuntimeError("The worker has not published its process ID yet.")
        job["status"] = "stopping"
        job["message"] = "Stop requested by the GUI."
        self._write_job(job)
        if os.name == "nt" and hasattr(signal, "CTRL_BREAK_EVENT"):
            os.kill(pid, signal.CTRL_BREAK_EVENT)
        else:
            os.kill(pid, signal.SIGTERM)
        return self.get_job(job_id)

    def read_log(self, job_id: str, *, max_lines: int = 80) -> str:
        job = self.get_job(job_id)
        log_path = Path(str(job["log_path"]))
        if not log_path.is_file():
            return ""
        with log_path.open("r", encoding="utf-8", errors="replace") as file:
            lines = file.readlines()
        return "".join(lines[-max_lines:])
