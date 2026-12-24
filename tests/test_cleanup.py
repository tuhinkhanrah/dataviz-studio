import fcntl
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from pydantic import ValidationError

from cli import cleanup
from config.cleanup import CleanupConfig, load_cleanup_config
from config.settings import Settings
from services.schedule_state import SlotState
from services import output_cleanup
from services.output_cleanup import OutputCleanupService


NOW = datetime(2030, 1, 20, tzinfo=timezone.utc)


@pytest.fixture
def cleanup_run(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None, output_base_dir=tmp_path / "output", state_dir=tmp_path / "state",
        youtube_token_dir=tmp_path / "secrets", youtube_client_secrets_file=tmp_path / "client.json",
        youtube_economics_channel_id="channel-one",
    )
    run = settings.output_base_dir / "economics" / "20291231T120000123456Z"
    run.mkdir(parents=True)
    for relative, content in {
        "dataset_summary.json": b"metadata",
        "script_blueprint.json": b"script",
        "run_metadata.json": b"settings",
        "subtitles.srt": b"captions",
        "thumbnail.png": b"thumbnail",
        "final_short.mp4": b"video",
        "audio/scene_01.mp3": b"audio",
        "audio/scene_01.boundaries.jsonl": b"timing",
        "charts/scene_01.png": b"chart",
        "hybrid_charts/scene_01.png": b"overlay",
        "visuals/scene_01.mp4": b"visual",
        "visuals/personal.mp4": b"personal",
    }.items():
        path = run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    directory = settings.state_dir / "scheduled_uploads" / "economics_short"
    directory.mkdir(parents=True)
    (directory / "job.lock").touch()
    (settings.state_dir / "economics.lock").touch()
    record = directory / "2030-01-01.json"
    state = SlotState(
        job_id="economics_short", niche="economics", channel_id="channel-one",
        config_hash="hash", publish_at=NOW - timedelta(days=14),
        stage="scheduled", video_path=str(run / "final_short.mp4"), video_id="video-one",
    )
    record.write_text(state.model_dump_json(), encoding="utf-8")
    publisher = MagicMock()
    publisher.get_video.return_value = {
        "id": "video-one",
        "status": {"privacyStatus": "public"},
        "snippet": {"publishedAt": (NOW - timedelta(days=10)).isoformat()},
    }
    authorize = MagicMock(return_value=publisher)
    monkeypatch.setattr(output_cleanup.YouTubePublisher, "authorize", authorize)
    return settings, run, record, state, publisher, authorize


def test_preview_is_read_only_and_apply_removes_only_generated_files(cleanup_run, capsys):
    settings, run, record, state, publisher, authorize = cleanup_run
    expected = [
        run / "final_short.mp4", run / "audio/scene_01.mp3", run / "charts/scene_01.png",
        run / "hybrid_charts/scene_01.png", run / "visuals/scene_01.mp4",
    ]
    OutputCleanupService(settings).run(retention_days=7, apply=False, now=NOW)
    preview = capsys.readouterr().out
    assert all(f"PREVIEW {path}" in preview and path.exists() for path in expected)
    assert "Would delete 5 files (28 bytes)" in preview
    assert record.read_text() == state.model_dump_json()
    authorize.assert_called_once_with(settings, "economics", allow_interactive=False)
    publisher.get_video.assert_called_once_with("video-one")

    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    output = capsys.readouterr().out
    assert all(f"DELETED {path}" in output and not path.exists() for path in expected)
    assert "Deleted 5 files (28 bytes)" in output
    assert all((run / name).exists() for name in (
        "dataset_summary.json", "script_blueprint.json", "run_metadata.json", "subtitles.srt",
        "thumbnail.png", "audio/scene_01.boundaries.jsonl", "visuals/personal.mp4",
    ))
    assert record.exists()
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert "Deleted 0 files" in capsys.readouterr().out


def test_rewrite_run_includes_prior_generated_audio_and_preserves_metadata(cleanup_run):
    settings, run, record, state, _, _ = cleanup_run
    rewrite = run / "rewrite_01"
    rewrite.mkdir()
    (rewrite / "dataset_summary.json").write_text("{}")
    (rewrite / "final_short.mp4").write_bytes(b"final")
    later_audio = run / "rewrite_02" / "audio" / "scene_01.mp3"
    later_audio.parent.mkdir(parents=True)
    later_audio.write_bytes(b"unrelated later attempt")
    state.video_path = str(rewrite / "final_short.mp4")
    record.write_text(state.model_dump_json())
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert not (rewrite / "final_short.mp4").exists()
    assert not (run / "audio/scene_01.mp3").exists()
    assert (run / "final_short.mp4").exists()
    assert (rewrite / "dataset_summary.json").exists()
    assert later_audio.exists()


def test_storyboard_cleanup_removes_generated_shots_but_preserves_records(cleanup_run):
    settings, run, _, _, _, _ = cleanup_run
    (run / "dataset_summary.json").rename(run / "story_context.json")
    (settings.state_dir / "economics_story.lock").touch()
    media = run / "storyboard_media"
    media.mkdir()
    for name in ("shot_0001.jpg", "shot_0001.mp4", "shot_0001.image.json", "character_person.jpg",
                 "character_person.character.json", "personal.jpg"):
        (media / name).write_bytes(b"fixture")
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert not (media / "shot_0001.jpg").exists()
    assert not (media / "shot_0001.mp4").exists()
    assert not (media / "character_person.jpg").exists()
    assert (media / "shot_0001.image.json").exists()
    assert (media / "character_person.character.json").exists()
    assert (media / "personal.jpg").exists()


def test_cleanup_removes_generated_short_images_and_preserves_records(cleanup_run):
    settings, run, _, _, _, _ = cleanup_run
    (run / "dataset_summary.json").rename(run / "story_context.json")
    (settings.state_dir / "economics_story.lock").touch()
    image = run / "visuals/scene_01.jpg"
    image.write_bytes(b"generated")
    record = run / "visuals/scene_01.image.json"
    record.write_text("{}")
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert not image.exists()
    assert record.exists()


@pytest.mark.parametrize("reason", [
    "private", "unlisted", "missing_date", "invalid_date", "naive_date", "recent_date",
    "different_id", "recent_schedule", "unfinished", "resolved", "channel_mismatch",
])
def test_unconfirmed_or_unfinished_runs_are_never_deleted(cleanup_run, reason, capsys):
    settings, run, record, state, publisher, _ = cleanup_run
    video = publisher.get_video.return_value
    if reason in ("private", "unlisted"):
        video["status"]["privacyStatus"] = reason
    elif reason == "missing_date":
        del video["snippet"]["publishedAt"]
    elif reason == "invalid_date":
        video["snippet"]["publishedAt"] = "invalid"
    elif reason == "naive_date":
        video["snippet"]["publishedAt"] = "2029-01-01T00:00:00"
    elif reason == "recent_date":
        video["snippet"]["publishedAt"] = (NOW - timedelta(days=6)).isoformat()
    elif reason == "different_id":
        video["id"] = "other"
    elif reason == "recent_schedule":
        state.publish_at = NOW - timedelta(days=6)
    elif reason == "unfinished":
        state.stage = "uploading"
    elif reason == "resolved":
        state.stage = "resolved"
    elif reason == "channel_mismatch":
        state.channel_id = "other"
    record.write_text(state.model_dump_json())
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert (run / "final_short.mp4").exists()
    assert "SKIP" in capsys.readouterr().out


def test_retention_uses_actual_publication_date(cleanup_run, capsys):
    settings, run, record, state, publisher, _ = cleanup_run
    state.publish_at = NOW - timedelta(days=45)
    record.write_text(state.model_dump_json())
    OutputCleanupService(settings).run(retention_days=30, apply=True, now=NOW)
    assert (run / "final_short.mp4").exists()
    publisher.get_video.assert_called_once()
    assert "SKIP" in capsys.readouterr().out


def test_story_run_requires_story_lock(cleanup_run, capsys):
    settings, run, _, _, _, _ = cleanup_run
    (run / "dataset_summary.json").rename(run / "story_context.json")
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert (run / "final_short.mp4").exists()
    assert "required pipeline lock is missing" in capsys.readouterr().out
    (settings.state_dir / "economics_story.lock").touch()
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert not (run / "final_short.mp4").exists()
    assert (run / "story_context.json").exists()


def test_api_failure_stops_without_deletion(cleanup_run):
    settings, run, _, _, publisher, _ = cleanup_run
    publisher.get_video.side_effect = RuntimeError("YouTube unavailable")
    with pytest.raises(RuntimeError, match="YouTube unavailable"):
        OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert (run / "final_short.mp4").exists()


def test_duplicate_slot_references_are_skipped(cleanup_run, capsys):
    settings, run, record, state, publisher, _ = cleanup_run
    state.stage = "uploaded"
    (record.parent / "2030-01-02.json").write_text(state.model_dump_json())
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert (run / "final_short.mp4").exists()
    publisher.get_video.assert_not_called()
    assert "referenced by multiple slots" in capsys.readouterr().out


@pytest.mark.parametrize("lock_name", ["job", "pipeline"])
def test_active_locks_prevent_deletion(cleanup_run, lock_name, capsys):
    settings, run, record, _, _, _ = cleanup_run
    path = record.parent / "job.lock" if lock_name == "job" else settings.state_dir / "economics.lock"
    with path.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert (run / "final_short.mp4").exists()
    assert "lock is held" in capsys.readouterr().out


def test_outside_run_and_protected_output_are_rejected(cleanup_run, tmp_path, capsys):
    settings, run, record, state, _, _ = cleanup_run
    state.video_path = str(tmp_path / "outside" / "final_short.mp4")
    record.write_text(state.model_dump_json())
    OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert (run / "final_short.mp4").exists()
    assert "outside the configured output" in capsys.readouterr().out
    settings = settings.model_copy(update={"state_dir": settings.output_base_dir / "state"})
    with pytest.raises(ValueError, match="overlaps protected"):
        OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)


@pytest.mark.parametrize("target", ["directory", "file"])
def test_symlinks_are_never_followed_or_deleted(cleanup_run, tmp_path, target):
    settings, run, _, _, _, _ = cleanup_run
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "scene_01.mp3"
    victim.write_bytes(b"untouched")
    if target == "directory":
        (run / "audio/scene_01.mp3").unlink()
        (run / "audio/scene_01.boundaries.jsonl").unlink()
        (run / "audio").rmdir()
        (run / "audio").symlink_to(outside, target_is_directory=True)
    else:
        (run / "audio/scene_01.mp3").unlink()
        (run / "audio/scene_01.mp3").symlink_to(victim)
    with pytest.raises((OSError, ValueError)):
        OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert victim.read_bytes() == b"untouched"
    assert (run / "final_short.mp4").exists()


def test_changed_file_stops_deletion(cleanup_run, monkeypatch):
    settings, run, _, _, _, _ = cleanup_run
    final = run / "final_short.mp4"
    original_stat = os.stat
    calls = 0

    def changing_stat(path, *args, **kwargs):
        nonlocal calls
        if path == "final_short.mp4" and kwargs.get("dir_fd") is not None:
            calls += 1
            if calls == 2:
                final.write_bytes(b"changed")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(output_cleanup.os, "stat", changing_stat)
    with pytest.raises(RuntimeError, match="File changed before deletion"):
        OutputCleanupService(settings).run(retention_days=7, apply=True, now=NOW)
    assert final.read_bytes() == b"changed"


def test_service_supports_injected_publisher_and_defaults_to_preview(cleanup_run):
    settings, run, _, _, publisher, authorize = cleanup_run
    factory = MagicMock(return_value=publisher)
    OutputCleanupService(settings, publisher_factory=factory).run(retention_days=7, now=NOW)
    factory.assert_called_once_with(settings, "economics")
    authorize.assert_not_called()
    assert (run / "final_short.mp4").exists()


@pytest.mark.parametrize("retention_days,apply", [(-1, False), (True, False), (7, "yes")])
def test_service_rejects_invalid_policy_before_touching_files(cleanup_run, retention_days, apply):
    settings, run, _, _, _, _ = cleanup_run
    with pytest.raises(ValueError):
        OutputCleanupService(settings).run(retention_days=retention_days, apply=apply, now=NOW)
    assert (run / "final_short.mp4").exists()


def test_example_config_and_cli_precedence(monkeypatch, cleanup_run, tmp_path, capsys):
    settings, _, _, _, _, _ = cleanup_run
    example = Path(__file__).resolve().parents[1] / "config/cleanup.example.yaml"
    assert load_cleanup_config(example) == CleanupConfig()
    monkeypatch.chdir(tmp_path)
    service = MagicMock()
    monkeypatch.setattr(cleanup, "Settings", lambda **kwargs: settings)
    monkeypatch.setattr(cleanup, "OutputCleanupService", lambda selected: service)
    monkeypatch.setattr("sys.argv", ["cli.cleanup"])
    assert cleanup.main() == 0
    service.run.assert_called_with(retention_days=7, apply=False)
    assert "using built-in cleanup defaults" in capsys.readouterr().out

    config = tmp_path / "config/cleanup.yaml"
    config.parent.mkdir()
    config.write_text("mode: manual\nretention_days: 45\n")
    assert cleanup.main() == 0
    service.run.assert_called_with(retention_days=45, apply=False)
    assert "Using cleanup configuration:" in capsys.readouterr().out

    monkeypatch.setattr("sys.argv", ["cli.cleanup", "--retention-days", "30"])
    assert cleanup.main() == 0
    service.run.assert_called_with(retention_days=30, apply=False)
    custom = tmp_path / "custom.yaml"
    custom.write_text("mode: manual\nretention_days: 60\n")
    monkeypatch.setattr("sys.argv", ["cli.cleanup", "--config", str(custom), "--apply"])
    assert cleanup.main() == 0
    service.run.assert_called_with(retention_days=60, apply=True)
    monkeypatch.setattr("sys.argv", ["cli.cleanup", "--retention-days", "-1"])
    with pytest.raises(SystemExit):
        cleanup.main()


@pytest.mark.parametrize("contents", [
    "mode: scheduler\n",
    "mode: manual\nretention_days: -1\n",
    "mode: manual\nretention_days: true\n",
    'mode: manual\nretention_days: "30"\n',
    "mode: manual\napply: true\n",
    "[]\n",
    "",
])
def test_invalid_config_blocks_apply(cleanup_run, monkeypatch, tmp_path, contents):
    settings, run, _, _, _, _ = cleanup_run
    config = tmp_path / "invalid.yaml"
    config.write_text(contents)
    service = MagicMock()
    monkeypatch.setattr(cleanup, "Settings", lambda **kwargs: settings)
    monkeypatch.setattr(cleanup, "OutputCleanupService", service)
    monkeypatch.setattr("sys.argv", ["cli.cleanup", "--config", str(config), "--apply"])
    with pytest.raises(ValidationError):
        cleanup.main()
    service.assert_not_called()
    assert (run / "final_short.mp4").exists()


def test_explicit_missing_or_broken_config_fails_closed(cleanup_run, monkeypatch, tmp_path):
    _, run, _, _, _, _ = cleanup_run
    missing = tmp_path / "missing.yaml"
    monkeypatch.setattr("sys.argv", ["cli.cleanup", "--config", str(missing), "--apply"])
    with pytest.raises(FileNotFoundError):
        cleanup.main()
    monkeypatch.chdir(tmp_path)
    default = tmp_path / "config/cleanup.yaml"
    default.parent.mkdir()
    default.symlink_to(missing)
    monkeypatch.setattr("sys.argv", ["cli.cleanup", "--apply"])
    with pytest.raises(FileNotFoundError):
        cleanup.main()
    assert (run / "final_short.mp4").exists()


def test_malformed_yaml_blocks_apply(cleanup_run, monkeypatch, tmp_path):
    _, run, _, _, _, _ = cleanup_run
    config = tmp_path / "invalid.yaml"
    config.write_text("retention_days: [\n")
    monkeypatch.setattr("sys.argv", ["cli.cleanup", "--config", str(config), "--apply"])
    with pytest.raises(yaml.YAMLError):
        cleanup.main()
    assert (run / "final_short.mp4").exists()


def test_cli_runs_with_config_in_isolated_environment(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    config = tmp_path / "cleanup.yaml"
    config.write_text("mode: manual\nretention_days: 30\n")
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "DATAVIZ_ENV_FILE": str(tmp_path / "missing.env"),
        "OUTPUT_BASE_DIR": str(output),
        "STATE_DIR": str(tmp_path / "state"),
        "YOUTUBE_TOKEN_DIR": str(tmp_path / "secrets"),
        "YOUTUBE_CLIENT_SECRETS_FILE": str(tmp_path / "client.json"),
    }
    result = subprocess.run(
        [sys.executable, "-m", "cli.cleanup", "--config", str(config)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=True,
    )
    assert "retention: 30 days" in result.stdout
    assert "Would delete 0 files" in result.stdout
    assert not (tmp_path / "state").exists()
