import json
from types import SimpleNamespace

import pytest

from scripts.amarel.watch_status import snapshot


def test_watcher_only_queries_owned_unfinished_ids(tmp_path, monkeypatch):
    manifest = tmp_path / "owned.json"
    manifest.write_text(
        json.dumps(
            {
                "jobs": [
                    {"id": "12", "name": "infergrid-a", "finished": False},
                    {"id": "13", "name": "infergrid-old", "finished": True},
                ]
            }
        )
    )

    def run(command, **kwargs):
        assert command[command.index("-j") + 1] == "12"
        return SimpleNamespace(stdout="12|infergrid-a|RUNNING|\n12.batch|batch|RUNNING|\n")

    monkeypatch.setattr("scripts.amarel.watch_status.subprocess.run", run)
    assert snapshot(manifest) == {"jobs": [{"id": "12", "state": "RUNNING"}]}
    manifest.write_text(json.dumps({"jobs": [{"id": "12", "name": "other", "finished": False}]}))
    with pytest.raises(ValueError, match="unowned"):
        snapshot(manifest)


def test_watcher_rejects_reused_job_identity(tmp_path, monkeypatch):
    manifest = tmp_path / "owned.json"
    manifest.write_text(json.dumps({"jobs": [{"id": "12", "name": "infergrid-a"}]}))
    monkeypatch.setattr(
        "scripts.amarel.watch_status.subprocess.run",
        lambda *a, **k: SimpleNamespace(stdout="12|other|COMPLETED|"),
    )
    with pytest.raises(ValueError, match="ownership"):
        snapshot(manifest)
