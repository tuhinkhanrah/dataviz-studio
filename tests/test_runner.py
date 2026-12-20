import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import runner
from config.settings import Settings


class ControlledStop:
    def __init__(self, after_wait):
        self.after_wait = after_wait
        self.stopped = False
        self.waits = []

    def is_set(self):
        return self.stopped

    def wait(self, seconds):
        self.waits.append(seconds)
        self.after_wait(self)
        return self.stopped


def write_config(path: Path, poll_seconds: int) -> None:
    path.write_text(json.dumps({"poll_seconds": poll_seconds, "jobs": []}))


def test_runner_reloads_poll_interval_and_launches_fresh_checks(tmp_path, monkeypatch):
    config = tmp_path / "schedule.yaml"
    write_config(config, 5)

    def after_wait(stop):
        if len(stop.waits) == 1:
            replacement = tmp_path / "replacement.yaml"
            write_config(replacement, 10)
            replacement.replace(config)
        else:
            stop.stopped = True

    stop = ControlledStop(after_wait)
    run = MagicMock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(runner.subprocess, "run", run)

    runner.run_loop(config, stop)

    assert stop.waits == [5, 10]
    assert run.call_count == 2
    assert run.call_args.args[0][-2:] == ["--config", str(config)]


def test_runner_reports_invalid_config_and_recovers(tmp_path, monkeypatch, caplog):
    config = tmp_path / "schedule.yaml"
    config.write_text("jobs: [")

    def after_wait(stop):
        if len(stop.waits) == 1:
            write_config(config, 5)
        else:
            stop.stopped = True

    stop = ControlledStop(after_wait)
    run = MagicMock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(runner.subprocess, "run", run)

    runner.run_loop(config, stop)

    assert "Cannot load schedule" in caplog.text
    assert stop.waits == [60, 5]
    run.assert_called_once()


def test_runner_reports_scheduler_failures(tmp_path, monkeypatch, caplog):
    config = tmp_path / "schedule.yaml"
    write_config(config, 5)
    stop = ControlledStop(lambda event: setattr(event, "stopped", True))
    monkeypatch.setattr(
        runner.subprocess, "run", MagicMock(return_value=SimpleNamespace(returncode=1)),
    )

    runner.run_loop(config, stop)

    assert "Scheduler exited with status 1" in caplog.text


def test_runner_finishes_current_check_before_stopping(tmp_path, monkeypatch):
    config = tmp_path / "schedule.yaml"
    write_config(config, 5)
    stop = ControlledStop(lambda event: None)

    def run(*args, **kwargs):
        stop.stopped = True
        return SimpleNamespace(returncode=0)

    check = MagicMock(side_effect=run)
    monkeypatch.setattr(runner.subprocess, "run", check)
    runner.run_loop(config, stop)
    check.assert_called_once()


def test_failure_notification_is_opt_in_redacted_and_disallows_redirects(monkeypatch, caplog):
    post = MagicMock(side_effect=runner.requests.RequestException("https://example.test/secret"))
    monkeypatch.setattr(runner.requests, "post", post)
    runner.notify_failure(Settings(_env_file=None), "scheduler_failed")
    post.assert_not_called()
    runner.notify_failure(
        Settings(_env_file=None, scheduler_failure_webhook_url="https://example.test/secret"),
        "scheduler_failed",
    )
    assert post.call_args.kwargs["allow_redirects"] is False
    assert post.call_args.kwargs["json"] == {
        "event": "scheduler_failed", "service": "dataviz-studio",
    }
    assert "secret" not in caplog.text
    assert "Could not send" in caplog.text


def test_runner_suppresses_repeated_failure_alerts_until_recovery(tmp_path, monkeypatch):
    config = tmp_path / "schedule.yaml"
    write_config(config, 5)
    stop = ControlledStop(lambda event: setattr(event, "stopped", len(event.waits) == 4))
    monkeypatch.setattr(runner.subprocess, "run", MagicMock(side_effect=[
        SimpleNamespace(returncode=1), SimpleNamespace(returncode=1),
        SimpleNamespace(returncode=0), SimpleNamespace(returncode=1),
    ]))
    notify = MagicMock()
    monkeypatch.setattr(runner, "notify_failure", notify)
    runner.run_loop(config, stop)
    assert [call.args[1] for call in notify.call_args_list] == ["scheduler_failed", "scheduler_failed"]


def test_runner_retries_failed_notification(tmp_path, monkeypatch):
    config = tmp_path / "schedule.yaml"
    write_config(config, 5)
    stop = ControlledStop(lambda event: setattr(event, "stopped", len(event.waits) == 2))
    monkeypatch.setattr(runner.subprocess, "run", MagicMock(return_value=SimpleNamespace(returncode=1)))
    notify = MagicMock(side_effect=[False, True])
    monkeypatch.setattr(runner, "notify_failure", notify)
    runner.run_loop(config, stop)
    assert notify.call_count == 2
