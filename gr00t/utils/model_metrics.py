import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


MODEL_METRICS_FILENAME = "model_metrics.json"
_METRIC_SECTIONS = {
    "inference_benchmarks",
    "open_loop_evaluations",
    "rollout_evaluations",
}


def resolve_metrics_output_dir(
    model_path: str | Path | None,
    metrics_output_dir: str | Path | None = None,
) -> Path | None:
    if metrics_output_dir is not None:
        output_dir = Path(metrics_output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    if model_path:
        local_model_path = Path(model_path).expanduser()
        if local_model_path.is_dir():
            return local_model_path.resolve()

    return None


def append_model_metrics(
    output_dir: str | Path,
    section: str,
    entry: dict[str, Any],
    model_metadata: dict[str, Any] | None = None,
) -> Path:
    if section not in _METRIC_SECTIONS:
        raise ValueError(f"Unsupported model metrics section: {section}")

    output_dir = Path(output_dir)
    report_path = output_dir / MODEL_METRICS_FILENAME
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or report.get("schema_version") != 1:
            raise ValueError(f"Unsupported or invalid model metrics file: {report_path}")
    else:
        report = {
            "schema_version": 1,
            "model": {},
            "inference_benchmarks": [],
            "open_loop_evaluations": [],
            "rollout_evaluations": [],
        }

    report.setdefault("model", {})
    report.setdefault("inference_benchmarks", [])
    report.setdefault("open_loop_evaluations", [])
    report.setdefault("rollout_evaluations", [])
    if model_metadata:
        report["model"].update(model_metadata)
    report[section].append(entry)

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_dir,
            prefix=f".{MODEL_METRICS_FILENAME}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(report, temporary_file, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, report_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return report_path
