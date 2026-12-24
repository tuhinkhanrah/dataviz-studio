import smtplib
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from cli import notifier
from services import scheduler as schedule
from config.notifications import NotificationSettings
from config.settings import Settings
from services.notification_email import EmailNotifier
from services.notification_events import NotificationEvent, slot_event
from services.notification_store import NotificationStore
from services.notification_worker import NotificationWorker
from services.runner_heartbeat import RunnerHeartbeat

UTC = timezone.utc


@pytest.fixture
def config():
    return NotificationSettings(
        _env_file=None, smtp_host="smtp.example.test", smtp_username="user",
        smtp_password="private-password", smtp_from="sender@example.test", smtp_to="to@example.test",
        notification_retry_seconds=5, notification_publication_poll_seconds=60,
    )


@pytest.fixture
def worker(tmp_path, config):
    settings = Settings(
        _env_file=None, state_dir=tmp_path, notifications_enabled=True,
        youtube_economics_channel_id="channel-one",
    )
    store = NotificationStore(tmp_path)
    sender = MagicMock()
    return NotificationWorker(settings, config, store, sender), sender


def make_slot(worker, now, publish_at=None):
    state = schedule.SlotState(
        job_id="job", niche="economics", channel_id="channel-one", config_hash="hash",
        publish_at=publish_at or now - timedelta(minutes=1), stage="scheduled", video_id="video-one",
    )
    state.notification_events.append(slot_event(
        "scheduled", job_id=state.job_id, niche=state.niche, slot=state.publish_at,
        stage=state.stage, video_id=state.video_id,
    ))
    directory = worker.settings.state_dir / "scheduled_uploads" / "job"
    directory.mkdir(parents=True, exist_ok=True)
    schedule._write_state(directory / "slot.json", state)
    return state


def test_smtp_requires_secure_transport_and_redacts_password(config, monkeypatch):
    client = MagicMock()
    client.__enter__.return_value = client
    smtp = MagicMock(return_value=client)
    monkeypatch.setattr("services.notification_email.smtplib.SMTP", smtp)
    EmailNotifier(config).send(NotificationEvent(
        event_id="test", kind="uploaded", occurred_at=datetime.now(UTC), video_id="video-one",
    ))
    client.starttls.assert_called_once()
    client.login.assert_called_once_with("user", "private-password")
    assert "private-password" not in repr(config)
    message = client.send_message.call_args.args[0]
    assert "https://youtu.be/video-one" in message.get_content()
    with pytest.raises(ValidationError):
        NotificationSettings(_env_file=None, **{**config.model_dump(), "smtp_security": "plain"})


def test_implicit_tls_uses_ssl_before_authentication(config, monkeypatch):
    client = MagicMock()
    client.__enter__.return_value = client
    smtp = MagicMock(return_value=client)
    monkeypatch.setattr("services.notification_email.smtplib.SMTP_SSL", smtp)
    secure = config.model_copy(update={"smtp_security": "tls", "smtp_port": 465})
    EmailNotifier(secure).send(NotificationEvent(event_id="test", kind="test", occurred_at=datetime.now(UTC)))
    assert smtp.call_args.kwargs["context"].check_hostname
    client.starttls.assert_not_called()
    client.login.assert_called_once()


def test_retry_persists_without_duplicate_events_and_smtp_errors_are_redacted(worker, caplog):
    instance, sender = worker
    now = datetime.now(UTC)
    event = NotificationEvent(event_id="one", kind="job_failed", occurred_at=now)
    instance.store.enqueue(event)
    instance.store.enqueue(event)
    sender.send.side_effect = [smtplib.SMTPException("private-password"), None]
    assert not instance.deliver(now + timedelta(seconds=1))
    assert not instance.store.pending(now + timedelta(seconds=2))
    assert instance.deliver(now + timedelta(seconds=7))
    assert instance.store.pending(now + timedelta(days=1)) == []
    assert sender.send.call_count == 2
    assert "private-password" not in caplog.text


def test_publication_requires_public_status_and_polls_at_bounded_interval(worker, monkeypatch):
    instance, sender = worker
    now = datetime.now(UTC)
    make_slot(instance, now)
    publisher = MagicMock()
    publisher.get_video.side_effect = [
        {"status": {"privacyStatus": "private"}},
        {"status": {"privacyStatus": "public"}},
    ]
    authorize = MagicMock(return_value=publisher)
    monkeypatch.setattr("services.notification_worker.YouTubePublisher.authorize", authorize)
    instance.collect(now)
    instance.collect(now + timedelta(seconds=30))
    assert publisher.get_video.call_count == 1
    instance.collect(now + timedelta(seconds=61))
    instance.collect(now + timedelta(seconds=122))
    assert publisher.get_video.call_count == 2
    instance.deliver(datetime.now(UTC) + timedelta(seconds=1))
    assert [call.args[0].kind for call in sender.send.call_args_list] == ["scheduled", "published"]
    authorize.assert_called_with(instance.settings, "economics", allow_interactive=False)


def test_old_slots_without_events_do_not_backfill(worker, monkeypatch):
    instance, _ = worker
    now = datetime.now(UTC)
    state = make_slot(instance, now)
    state.notification_events = []
    path = instance.settings.state_dir / "scheduled_uploads" / "job" / "slot.json"
    schedule._write_state(path, state)
    authorize = MagicMock()
    monkeypatch.setattr("services.notification_worker.YouTubePublisher.authorize", authorize)
    instance.collect(now)
    assert not instance.store.pending(now + timedelta(seconds=1))
    authorize.assert_not_called()


def test_publication_expiry_reports_unconfirmed_without_claiming_public(worker, monkeypatch):
    instance, sender = worker
    now = datetime.now(UTC)
    make_slot(instance, now, now - timedelta(days=8))
    publisher = MagicMock()
    publisher.get_video.return_value = {"status": {"privacyStatus": "private"}}
    monkeypatch.setattr("services.notification_worker.YouTubePublisher.authorize", lambda *a, **k: publisher)
    instance.collect(now)
    instance.collect(now + timedelta(seconds=61))
    instance.deliver(datetime.now(UTC) + timedelta(seconds=1))
    assert [call.args[0].kind for call in sender.send.call_args_list] == ["scheduled", "publication_unconfirmed"]
    publisher.get_video.assert_called_once()


def test_publication_authentication_failure_does_not_block_email(worker, monkeypatch, caplog):
    instance, sender = worker
    now = datetime.now(UTC)
    make_slot(instance, now)
    authorize = MagicMock(side_effect=RuntimeError("private-password"))
    monkeypatch.setattr("services.notification_worker.YouTubePublisher.authorize", authorize)
    instance.collect(now)
    instance.collect(now + timedelta(seconds=30))
    instance.deliver(datetime.now(UTC) + timedelta(seconds=1))
    assert [call.args[0].kind for call in sender.send.call_args_list] == ["scheduled"]
    authorize.assert_called_once()
    assert "private-password" not in caplog.text


def test_heartbeat_waits_for_startup_then_alerts_once_and_recovers(worker):
    instance, sender = worker
    now = datetime.now(UTC)
    instance.started_at = now
    instance.monitor_runner(now + timedelta(seconds=179))
    assert not instance.store.pending(now + timedelta(seconds=180))
    with RunnerHeartbeat(instance.settings.state_dir, interval=60):
        instance.monitor_runner(datetime.now(UTC))
    instance.monitor_runner(now + timedelta(seconds=181))
    instance.monitor_runner(now + timedelta(seconds=182))
    instance.deliver(now + timedelta(seconds=183))
    assert [call.args[0].kind for call in sender.send.call_args_list] == ["runner_stopped"]


def test_missing_runner_alerts_after_startup_grace(worker):
    instance, sender = worker
    now = datetime.now(UTC)
    instance.started_at = now
    instance.monitor_runner(now + timedelta(seconds=179))
    instance.monitor_runner(now + timedelta(seconds=181))
    instance.deliver(now + timedelta(seconds=182))
    assert [call.args[0].kind for call in sender.send.call_args_list] == ["runner_stopped"]


def test_notifier_is_disabled_by_default(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("DATAVIZ_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.delenv("NOTIFICATIONS_ENABLED", raising=False)
    monkeypatch.setattr("sys.argv", ["cli.notifier"])
    assert notifier.main() == 1
    assert "NOTIFICATIONS_ENABLED=true" in caplog.text


def test_test_email_command_sends_only_a_test_event(tmp_path, config, monkeypatch):
    settings = Settings(_env_file=None, state_dir=tmp_path, notifications_enabled=True)
    sender = MagicMock()
    monkeypatch.setattr(notifier, "Settings", lambda **kwargs: settings)
    monkeypatch.setattr(notifier, "NotificationSettings", lambda **kwargs: config)
    monkeypatch.setattr(notifier, "EmailNotifier", lambda settings: sender)
    monkeypatch.setattr("sys.argv", ["cli.notifier", "--test-email"])
    assert notifier.main() == 0
    assert sender.send.call_args.args[0].kind == "test"
    assert not (tmp_path / "notifications.sqlite3").exists()
