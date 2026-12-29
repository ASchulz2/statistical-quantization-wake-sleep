"""Worker entry point used by the NiceGUI process manager."""

from __future__ import annotations

import argparse
import io
import json
import os
import signal
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _update_state(path: Path, **updates: Any) -> None:
    with path.open("r", encoding="utf-8") as file:
        state = json.load(file)
    state.update(updates)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(state, file, indent=2, ensure_ascii=False)
        file.write("\n")
    temporary.replace(path)


def _handle_stop_signal(signum: int, frame: object) -> None:
    raise KeyboardInterrupt(f"Received stop signal {signum}.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an experiment-manager worker.")
    parser.add_argument("--job-state", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("train", "generate"), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num-images", type=int, default=32)
    parser.add_argument("--columns", type=int, default=8)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--std-scale", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    project_root = args.project_root.resolve()
    sys.path.insert(0, str(project_root))
    signal.signal(signal.SIGTERM, _handle_stop_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_stop_signal)

    _update_state(
        args.job_state,
        status="running",
        pid=os.getpid(),
        started_at=_now(),
        message=None,
    )
    try:
        if args.mode == "train":
            if args.config is None:
                raise ValueError("Training worker requires --config.")
            from statistical_wake_sleep.experiment.cli import main as train_main

            cli_arguments = ["--config", str(args.config.resolve())]
            if args.resume:
                cli_arguments.append("--resume")
            train_main(cli_arguments)
        else:
            if args.checkpoint is None or args.output_dir is None:
                raise ValueError(
                    "Generation worker requires --checkpoint and --output-dir."
                )
            from scripts.generate_from_checkpoint import main as generate_main

            # The existing generation CLI exits after its first round when
            # standard input is closed; the GUI owns the generation controls.
            previous_stdin = sys.stdin
            try:
                sys.stdin = io.StringIO("\n")
                generate_main(
                    [
                        "--checkpoint",
                        str(args.checkpoint.resolve()),
                        "--output-dir",
                        str(args.output_dir.resolve()),
                        "--num-images",
                        str(args.num_images),
                        "--columns",
                        str(args.columns),
                        "--seed",
                        str(args.seed),
                        "--std-scale",
                        str(args.std_scale),
                        "--device",
                        args.device,
                    ]
                )
            finally:
                sys.stdin = previous_stdin
        _update_state(
            args.job_state,
            status="succeeded",
            exit_code=0,
            finished_at=_now(),
            message=None,
        )
    except KeyboardInterrupt as error:
        _update_state(
            args.job_state,
            status="cancelled",
            exit_code=130,
            finished_at=_now(),
            message=str(error) or "Worker stopped.",
        )
        raise SystemExit(130) from error
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 1
        status = "succeeded" if code == 0 else "failed"
        _update_state(
            args.job_state,
            status=status,
            exit_code=code,
            finished_at=_now(),
            message=None if code == 0 else f"Worker exited with code {code}.",
        )
        if code:
            raise
    except BaseException as error:
        traceback.print_exc()
        _update_state(
            args.job_state,
            status="failed",
            exit_code=1,
            finished_at=_now(),
            message=f"{type(error).__name__}: {error}",
        )
        raise



if __name__ == "__main__":
    main()
