"""Local NiceGUI dashboard for Wake-Sleep experiment management.

Run from the repository root with pip install -e ".[gui]" followed by ws-gui.
The interface binds to localhost by default.
"""

from __future__ import annotations

import base64
import csv
import json
import os
from pathlib import Path
from typing import Any

from nicegui import ui

from statistical_wake_sleep.experiment.config_io import (
    save_experiment_config,
    validate_config_text,
)
from statistical_wake_sleep.experiment.paths import ExperimentPaths
from statistical_wake_sleep.gui.jobs import JobManager

PROJECT_ROOT = Path(os.environ.get("WS_PROJECT_ROOT", Path.cwd())).expanduser().resolve()
CONFIG_DIR = PROJECT_ROOT / "configs"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
JOB_MANAGER = JobManager(PROJECT_ROOT)


def _config_files() -> list[Path]:
    return sorted(CONFIG_DIR.glob("*.json"), key=lambda path: path.name.casefold())


def _config_options() -> dict[str, str]:
    return {str(path.resolve()): path.name for path in _config_files()}


def _discover_run_dirs() -> list[Path]:
    candidates: set[Path] = set()
    for job in JOB_MANAGER.list_jobs():
        run_dir = job.get("run_dir")
        if isinstance(run_dir, str):
            path = Path(run_dir)
            if (path / "history.json").is_file():
                candidates.add(path.resolve())
    for root_name in ("runs", "checkpoints"):
        root = PROJECT_ROOT / root_name
        if root.is_dir():
            candidates.update(
                path.parent.resolve()
                for path in root.rglob("history.json")
                if path.is_file()
            )
    return sorted(candidates, key=lambda path: str(path).casefold(), reverse=True)


def _run_options() -> dict[str, str]:
    return {
        str(path): (
            str(path.relative_to(PROJECT_ROOT))
            if path.is_relative_to(PROJECT_ROOT)
            else str(path)
        )
        for path in _discover_run_dirs()
    }


def _checkpoint_options() -> dict[str, str]:
    options: dict[str, str] = {}
    checkpoint_names = (
        "best.pt",
        "latest.pt",
        "best_mutual_information.pt",
        "best_reconstruction_nll.pt",
        "best_soft_commitment.pt",
    )
    for run_dir in _discover_run_dirs():
        for name in checkpoint_names:
            path = run_dir / name
            if path.is_file():
                options[str(path)] = f"{run_dir.name} / {name}"
    return options


def _image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _history_summary(history: dict[str, Any]) -> list[dict[str, str]]:
    fields = (
        ("Completed epochs", "completed_epochs"),
        ("Best Wake epoch", "best_epoch"),
        ("Best validation Wake loss", "best_validation_wake_loss"),
        ("Best MI epoch", "best_mutual_information_epoch"),
        ("Best validation MI", "best_validation_mutual_information"),
        ("Best reconstruction epoch", "best_reconstruction_nll_epoch"),
        ("Best reconstruction NLL", "best_validation_reconstruction_nll"),
    )
    return [
        {"metric": label, "value": str(history.get(key, "—"))}
        for label, key in fields
        if key in history
    ]


def _show_history(run_dir: Path, container: Any) -> None:
    container.clear()
    history_path = run_dir / "history.json"
    if not history_path.is_file():
        with container:
            ui.label("No history.json has been written for this run yet.")
        return
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        with container:
            ui.label(f"Could not read experiment history: {error}").classes("text-negative")
        return

    with container:
        ui.label(str(run_dir)).classes("text-caption text-grey-7")
        ui.table(
            columns=[
                {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
                {"name": "value", "label": "Value", "field": "value", "align": "left"},
            ],
            rows=_history_summary(history),
            row_key="metric",
        ).classes("w-full")
        runtime = history.get("runtime_summary")
        if isinstance(runtime, dict):
            ui.label(
                "Measured training + validation time: "
                f"{runtime.get('total_training_validation_seconds', '—')} seconds; "
                f"mean epoch: {runtime.get('mean_epoch_seconds', '—')} seconds"
            ).classes("text-caption")
        plot_files = sorted((run_dir / "plots").glob("*.png"))
        if plot_files:
            ui.label("Experiment plots").classes("text-h6")
            with ui.row().classes("w-full flex-wrap"):
                for plot_path in plot_files[:12]:
                    with ui.card().classes("w-[360px]"):
                        ui.label(plot_path.name).classes("text-caption")
                        ui.image(_image_data_uri(plot_path)).classes("w-full")
        else:
            ui.label("Plots are not available yet.")


def _show_reports(run_dir: Path, container: Any) -> None:
    container.clear()
    diagnostics = run_dir / "diagnostics"
    csv_files = sorted(diagnostics.glob("*.csv")) if diagnostics.is_dir() else []
    with container:
        if not csv_files:
            ui.label("No CSV diagnostic reports are available for this run.")
            return
        for csv_path in csv_files:
            with ui.expansion(csv_path.name, icon="table_chart"):
                try:
                    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
                        reader = csv.DictReader(file)
                        field_names = reader.fieldnames or []
                        rows = list(reader)[:50]
                    if not field_names:
                        ui.label("The CSV report has no header row.")
                        continue
                    columns = [
                        {
                            "name": name,
                            "label": name.replace("_", " ").title(),
                            "field": name,
                            "align": "left",
                        }
                        for name in field_names
                    ]
                    ui.table(
                        columns=columns,
                        rows=rows,
                        row_key=field_names[0],
                    ).classes("w-full")
                    ui.label("Showing at most the first 50 rows.").classes("text-caption")
                except (OSError, csv.Error) as error:
                    ui.label(f"Could not read report: {error}").classes("text-negative")


def _make_default_config() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "new_wake_sleep_experiment",
        "description": "Edit the settings and options for a new experiment.",
        "settings": {
            "dataset": "MNIST",
            "data_dir": "data",
            "seed": 42,
            "batch_size": 128,
            "validation_fraction": 0.2,
            "num_posterior_samples": 2,
            "download": True,
            "learning_rate": 0.001,
        },
        "options": {
            "epochs": 20,
            "warmup_epochs": 5,
            "categorical_prior": "learned",
            "wake_codebook_estimator": "sampled",
            "codebook_update": "gradient",
        },
        "checkpoint_root": "runs/new_wake_sleep_experiment",
    }


@ui.page("/")
def dashboard() -> None:
    """Render the local experiment-management dashboard."""
    ui.page_title("Wake–Sleep Experiment Manager")
    with ui.header().classes("items-center justify-between"):
        with ui.row().classes("items-center"):
            ui.icon("biotech", size="md")
            ui.label("Wake–Sleep Experiment Manager").classes("text-h6")
        ui.label("Local workspace").classes("text-caption")
    ui.label(
        f"Project: {PROJECT_ROOT}  ·  Configurations: {CONFIG_DIR}"
    ).classes("text-caption text-grey-7")

    with ui.tabs().classes("w-full") as tabs:
        config_tab = ui.tab("Configuration", icon="tune")
        training_tab = ui.tab("Training", icon="model_training")
        results_tab = ui.tab("Results", icon="query_stats")
        reports_tab = ui.tab("Reports", icon="summarize")
        generation_tab = ui.tab("Generation", icon="image")

    with ui.tab_panels(tabs, value=config_tab).classes("w-full"):
        with ui.tab_panel(config_tab):
            ui.markdown(
                "Load, validate, and save versioned JSON configuration files. "
                "Relative paths in a configuration are resolved from the repository root."
            )
            config_select = ui.select(
                _config_options(),
                label="Configuration file",
                value=next(iter(_config_options()), None),
                with_input=True,
            ).classes("w-full")
            filename_input = ui.input(
                "Save as",
                value=(
                    Path(config_select.value).name
                    if config_select.value
                    else "new_experiment.json"
                ),
            ).classes("w-full")
            initial_text = (
                Path(config_select.value).read_text(encoding="utf-8")
                if config_select.value
                else json.dumps(_make_default_config(), indent=2)
            )
            editor = ui.textarea("JSON configuration", value=initial_text).props(
                "autogrow"
            ).classes("w-full font-mono")
            validation_label = ui.label("Configuration not yet validated.").classes(
                "text-caption"
            )

            def load_selected_config() -> None:
                selected = config_select.value
                if not selected:
                    ui.notify("Select a configuration file first.", type="warning")
                    return
                try:
                    editor.set_value(Path(selected).read_text(encoding="utf-8"))
                    filename_input.set_value(Path(selected).name)
                    validation_label.set_text(f"Loaded {Path(selected).name}")
                except OSError as error:
                    ui.notify(str(error), type="negative")

            def validate_editor() -> None:
                try:
                    document = validate_config_text(
                        editor.value or "",
                        base_dir=PROJECT_ROOT,
                    )
                    run_path = ExperimentPaths.create(
                        document.options,
                        document.settings,
                        document.checkpoint_root,
                    ).checkpoint_dir
                    validation_label.set_text(
                        f"Valid · {document.name} · {document.settings.dataset} · "
                        f"{document.options.epochs} epochs · output: {run_path}"
                    )
                    ui.notify("Configuration is valid.", type="positive")
                except (TypeError, ValueError, OSError) as error:
                    validation_label.set_text(f"Invalid: {error}")
                    ui.notify(str(error), type="negative")

            def save_editor() -> None:
                try:
                    filename = (filename_input.value or "").strip()
                    if not filename:
                        raise ValueError("Enter a JSON filename.")
                    if Path(filename).name != filename or filename in {".", ".."}:
                        raise ValueError("Save the configuration directly in the configs folder.")
                    if not filename.lower().endswith(".json"):
                        filename += ".json"
                    payload = json.loads(editor.value or "")
                    target = save_experiment_config(
                        CONFIG_DIR / filename,
                        payload,
                        base_dir=PROJECT_ROOT,
                    )
                    config_select.set_options(
                        _config_options(),
                        value=str(target.resolve()),
                    )
                    filename_input.set_value(target.name)
                    validation_label.set_text(f"Saved validated configuration: {target.name}")
                    ui.notify(f"Saved {target.name}", type="positive")
                except (TypeError, ValueError, OSError, json.JSONDecodeError) as error:
                    validation_label.set_text(f"Could not save: {error}")
                    ui.notify(str(error), type="negative")

            with ui.row().classes("w-full"):
                ui.button("Load selected", on_click=load_selected_config, icon="folder_open")
                ui.button("Validate JSON", on_click=validate_editor, icon="fact_check")
                ui.button("Save configuration", on_click=save_editor, icon="save").props(
                    "color=primary"
                )
                ui.button(
                    "New template",
                    on_click=lambda: (
                        editor.set_value(json.dumps(_make_default_config(), indent=2)),
                        filename_input.set_value("new_experiment.json"),
                    ),
                    icon="note_add",
                )

        with ui.tab_panel(training_tab):
            ui.markdown(
                "Start a new run or resume its most recent checkpoint. Only one "
                "worker is allowed at a time because experiments share the local GPU."
            )
            training_config = ui.select(
                _config_options(),
                label="Experiment configuration",
                value=next(iter(_config_options()), None),
                with_input=True,
            ).classes("w-full")
            jobs_container = ui.column().classes("w-full")
            log_container = ui.textarea("Selected worker log").props(
                "readonly autogrow"
            ).classes("w-full font-mono")

            def start_training(*, resume: bool) -> None:
                selected = training_config.value
                if not selected:
                    ui.notify("Choose a configuration file.", type="warning")
                    return
                try:
                    job = JOB_MANAGER.start_training(selected, resume=resume)
                    ui.notify(
                        f"{'Resuming' if resume else 'Started'} job {job['job_id']}",
                        type="positive",
                    )
                    refresh_jobs()
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    ui.notify(str(error), type="negative")

            def stop_job(job_id: str) -> None:
                try:
                    JOB_MANAGER.stop_job(job_id)
                    ui.notify(f"Stop requested for {job_id}.", type="warning")
                    refresh_jobs()
                except (OSError, RuntimeError, ValueError) as error:
                    ui.notify(str(error), type="negative")

            def refresh_jobs() -> None:
                jobs = JOB_MANAGER.list_jobs()
                jobs_container.clear()
                with jobs_container:
                    if not jobs:
                        ui.label("No jobs have been started from this interface.")
                    for job in jobs[:20]:
                        with ui.card().classes("w-full"):
                            with ui.row().classes("items-center justify-between"):
                                ui.label(
                                    f"{job.get('mode', 'job')} · {job.get('job_id')} · "
                                    f"{job.get('status')}"
                                ).classes("font-medium")
                                if job.get("status") in {"queued", "running", "stopping"}:
                                    ui.button(
                                        "Stop",
                                        on_click=lambda job_id=job["job_id"]: stop_job(job_id),
                                        icon="stop",
                                    ).props("color=negative flat")
                            ui.label(str(job.get("run_dir", ""))).classes("text-caption")
                            if job.get("message"):
                                ui.label(str(job["message"])).classes("text-caption")
                if jobs:
                    latest = jobs[0]
                    try:
                        log_container.set_value(
                            JOB_MANAGER.read_log(str(latest["job_id"]))
                        )
                    except (OSError, KeyError):
                        pass

            def refresh_training_configs() -> None:
                options = _config_options()
                current = training_config.value
                value = current if current in options else next(iter(options), None)
                training_config.set_options(options, value=value)

            with ui.row().classes("items-center"):
                ui.button(
                    "Refresh configs",
                    on_click=refresh_training_configs,
                    icon="refresh",
                )
                ui.button(
                    "Start new training",
                    on_click=lambda: start_training(resume=False),
                    icon="play_arrow",
                ).props("color=primary")
                ui.button(
                    "Resume training",
                    on_click=lambda: start_training(resume=True),
                    icon="restart_alt",
                )
            ui.label("Jobs").classes("text-h6")
            refresh_jobs()
            ui.timer(3.0, refresh_jobs)

        with ui.tab_panel(results_tab):
            ui.markdown(
                "Browse saved experiment history and plots. History is read directly "
                "from each run's atomically updated history.json file."
            )
            result_select = ui.select(
                _run_options(),
                label="Experiment run",
                with_input=True,
            ).classes("w-full")
            result_container = ui.column().classes("w-full")

            def show_selected_result() -> None:
                if result_select.value:
                    _show_history(Path(result_select.value), result_container)

            def refresh_results() -> None:
                options = _run_options()
                current = result_select.value
                value = current if current in options else next(iter(options), None)
                result_select.set_options(options, value=value)
                if value:
                    _show_history(Path(value), result_container)

            ui.button("Refresh runs", on_click=refresh_results, icon="refresh")
            result_select.on_value_change(lambda _: show_selected_result())
            refresh_results()

        with ui.tab_panel(reports_tab):
            ui.markdown(
                "Inspect CSV diagnostics and report tables generated by the experiment runner."
            )
            report_select = ui.select(
                _run_options(),
                label="Experiment run",
                with_input=True,
            ).classes("w-full")
            report_container = ui.column().classes("w-full")

            def show_selected_reports() -> None:
                if report_select.value:
                    _show_reports(Path(report_select.value), report_container)

            def refresh_reports() -> None:
                options = _run_options()
                current = report_select.value
                value = current if current in options else next(iter(options), None)
                report_select.set_options(options, value=value)
                if value:
                    _show_reports(Path(value), report_container)

            ui.button("Refresh reports", on_click=refresh_reports, icon="refresh")
            report_select.on_value_change(lambda _: show_selected_reports())
            refresh_reports()

        with ui.tab_panel(generation_tab):
            ui.markdown(
                "Choose a trained checkpoint and launch one generation batch. "
                "The worker reconstructs the model from checkpoint metadata."
            )
            checkpoint_select = ui.select(
                _checkpoint_options(),
                label="Checkpoint",
                with_input=True,
            ).classes("w-full")
            num_images = ui.number("Number of images", value=32, min=1, max=512, step=1)
            columns = ui.number("Grid columns", value=8, min=1, max=32, step=1)
            seed = ui.number("Generation seed", value=45, min=0, step=1)
            std_scale = ui.number(
                "Codebook standard-deviation scale",
                value=1.0,
                min=0.0,
                step=0.1,
            )
            device = ui.select(
                ["auto", "cuda", "cpu"],
                value="auto",
                label="Inference device",
            )
            generation_status = ui.label("No generation job submitted.")
            generation_images = ui.row().classes("w-full flex-wrap")

            def refresh_checkpoints() -> None:
                options = _checkpoint_options()
                current = checkpoint_select.value
                value = current if current in options else next(iter(options), None)
                checkpoint_select.set_options(options, value=value)

            def start_generation() -> None:
                if not checkpoint_select.value:
                    ui.notify(
                        "No checkpoint is available. Train or select a run first.",
                        type="warning",
                    )
                    return
                try:
                    job = JOB_MANAGER.start_generation(
                        checkpoint_select.value,
                        num_images=int(num_images.value),
                        columns=int(columns.value),
                        seed=int(seed.value),
                        standard_deviation_scale=float(std_scale.value),
                        device=str(device.value),
                    )
                    generation_status.set_text(
                        f"Generation job {job['job_id']} submitted."
                    )
                    ui.notify("Generation started.", type="positive")
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    ui.notify(str(error), type="negative")

            def show_generation_outputs() -> None:
                generation_images.clear()
                for job in JOB_MANAGER.list_jobs():
                    if job.get("mode") != "generate":
                        continue
                    output_value = job.get("output_dir")
                    if not isinstance(output_value, str):
                        continue
                    output_dir = Path(output_value)
                    images = sorted(output_dir.glob("*.png")) if output_dir.is_dir() else []
                    if not images:
                        continue
                    with generation_images:
                        ui.label(f"Job {job.get('job_id')} · {job.get('status')}").classes(
                            "text-subtitle2"
                        )
                        for image_path in images[-6:]:
                            with ui.card().classes("w-[320px]"):
                                ui.label(image_path.name).classes("text-caption")
                                ui.image(_image_data_uri(image_path)).classes("w-full")
                    break

            with ui.row().classes("items-center"):
                ui.button("Refresh checkpoints", on_click=refresh_checkpoints, icon="refresh")
                ui.button(
                    "Generate",
                    on_click=start_generation,
                    icon="auto_awesome",
                ).props("color=primary")
            show_generation_outputs()
            ui.timer(5.0, show_generation_outputs)

    ui.label(
        "This interface is intended for trusted local use. It does not provide "
        "authentication or remote-user isolation."
    ).classes("text-caption text-grey-7")


def main() -> None:
    """Start the local NiceGUI server."""
    host = os.environ.get("WS_GUI_HOST", "127.0.0.1")
    port = int(os.environ.get("WS_GUI_PORT", "8080"))
    ui.run(
        host=host,
        port=port,
        title="Wake–Sleep Experiment Manager",
        reload=False,
        show=True,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
