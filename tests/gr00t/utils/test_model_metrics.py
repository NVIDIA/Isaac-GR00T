import json

from gr00t.utils.model_metrics import append_model_metrics, resolve_metrics_output_dir
import pytest


def test_model_metrics_append_preserves_runs_and_model_metadata(tmp_path):
    append_model_metrics(
        tmp_path,
        "inference_benchmarks",
        {"timestamp_utc": "2026-01-01T00:00:00+00:00"},
        model_metadata={"parameter_counts": {"dit": 123}},
    )
    report_path = append_model_metrics(
        tmp_path,
        "rollout_evaluations",
        {"success_rate": 0.75},
    )
    append_model_metrics(
        tmp_path,
        "open_loop_evaluations",
        {"average_unnormalized_action_mse": 1.25},
    )
    append_model_metrics(
        tmp_path,
        "inference_benchmarks",
        {"timestamp_utc": "2026-01-02T00:00:00+00:00"},
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["model"]["parameter_counts"]["dit"] == 123
    assert len(report["inference_benchmarks"]) == 2
    assert report["rollout_evaluations"] == [{"success_rate": 0.75}]
    assert report["open_loop_evaluations"] == [{"average_unnormalized_action_mse": 1.25}]


def test_resolve_metrics_output_dir_uses_model_folder_or_explicit_dir(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    assert resolve_metrics_output_dir(model_dir) == model_dir.resolve()

    explicit_dir = tmp_path / "reports" / "model"
    assert resolve_metrics_output_dir("org/model", explicit_dir) == explicit_dir.resolve()
    assert explicit_dir.is_dir()
    assert resolve_metrics_output_dir("org/model") is None


def test_open_loop_append_preserves_older_report_sections(tmp_path):
    report_path = tmp_path / "model_metrics.json"
    report_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": {"parameter_counts": {"dit": 123}},
                "inference_benchmarks": [{"latency": {"e2e": 12.0}}],
                "rollout_evaluations": [{"success_rate": 0.75}],
            }
        ),
        encoding="utf-8",
    )

    append_model_metrics(
        tmp_path,
        "open_loop_evaluations",
        {"average_unnormalized_action_mse": 1.25},
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["model"]["parameter_counts"]["dit"] == 123
    assert report["inference_benchmarks"] == [{"latency": {"e2e": 12.0}}]
    assert report["rollout_evaluations"] == [{"success_rate": 0.75}]
    assert report["open_loop_evaluations"] == [{"average_unnormalized_action_mse": 1.25}]


def test_model_metrics_rejects_unknown_section(tmp_path):
    with pytest.raises(ValueError, match="Unsupported model metrics section"):
        append_model_metrics(tmp_path, "other", {})
