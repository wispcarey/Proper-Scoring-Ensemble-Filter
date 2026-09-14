"""Download validation must reject damaged or escaping artifact paths."""

import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("paper_artifacts", Path(__file__).parents[1] / "scripts/paper_artifacts.py")
artifacts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(artifacts)


def test_artifact_verifier_detects_corruption_and_missing_files(tmp_path):
    sample = tmp_path / "checkpoint.pth"
    sample.write_bytes(b"original")
    entry = {"path": sample.name, "size_bytes": 8, "sha256": artifacts.sha256(sample)}
    assert artifacts.verify(tmp_path, [entry]) == []
    sample.write_bytes(b"modified")
    assert "SHA256 mismatch" in artifacts.verify(tmp_path, [entry])[0]
    sample.unlink()
    assert "Missing" in artifacts.verify(tmp_path, [entry])[0]


def test_artifact_path_cannot_escape_root(tmp_path):
    with pytest.raises(ValueError):
        artifacts.artifact_path(tmp_path, "../outside")


def test_checkpoint_loading_requires_a_real_file(tmp_path):
    from psef.training.checkpoints import load_checkpoint
    import torch

    with pytest.raises(FileNotFoundError):
        load_checkpoint(torch.nn.Linear(1, 1), filename=tmp_path / "missing.pth")


def test_plotting_distinguishes_archived_and_rerun_records(tmp_path, monkeypatch):
    import json
    import sys

    monkeypatch.setitem(sys.modules, "paper_artifacts", artifacts)
    plot_spec = importlib.util.spec_from_file_location(
        "reproduce_figures", Path(__file__).parents[1] / "scripts/reproduce_figures.py"
    )
    plotting = importlib.util.module_from_spec(plot_spec)
    plot_spec.loader.exec_module(plotting)
    record = tmp_path / "result.pt"
    record.write_bytes(b"archive")
    entry = {"path": record.name, "size_bytes": 7, "sha256": artifacts.sha256(record),
             "dataset": "lorenz63"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [entry]}))
    record.write_bytes(b"new run")
    monkeypatch.setattr(plotting, "ROOT", tmp_path)
    monkeypatch.setattr(plotting, "MANIFEST", manifest)
    monkeypatch.setattr(plotting, "selected_files", lambda manifest, bundle: manifest["files"])
    runs = []
    monkeypatch.setattr(plotting.subprocess, "run", lambda command, **kwargs: runs.append(command))
    monkeypatch.setattr(sys, "argv", ["reproduce_figures.py", "--dataset", "lorenz63"])
    with pytest.raises(SystemExit, match="SHA256 mismatch"):
        plotting.main()
    assert not runs
    monkeypatch.setattr(sys, "argv", ["reproduce_figures.py", "--dataset", "lorenz63", "--source", "local"])
    plotting.main()
    assert len(runs) == 1
    assert runs[0][-2:] == ["--worker", "lorenz63"]
