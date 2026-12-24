import argparse
import logging
import os
import signal
import sqlite3
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit
from uuid import uuid4

import requests
import yaml
from pydantic import ValidationError

from config.schedule import load_config
from config.settings import Settings
from services.notification_events import NotificationEvent
from services.notification_store import NotificationStore
from services.runner_heartbeat import RunnerHeartbeat

logger = logging.getLogger(__name__)


def notify_failure(settings: Settings, event: str) -> bool:
    secret = settings.scheduler_failure_webhook_url
    if secret is None:
        return True
    url = secret.get_secret_value()
    try:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
            raise ValueError("Invalid webhook URL")
        response = requests.post(
            url, json={"event": event, "service": "yt-studio"},
            timeout=10, allow_redirects=False,
        )
        if not 200 <= response.status_code < 300:
            logger.error("Failure notification rejected with HTTP status %s.", response.status_code)
            return False
        return True
    except (requests.RequestException, ValueError):
        logger.error("Could not send failure notification; check the webhook configuration and connectivity.")
        return False


def run_loop(config_path: Path, stop: Event, settings: Settings | None = None) -> None:
    poll_seconds = 900
    settings = settings or Settings(_env_file=os.environ.get("DATAVIZ_ENV_FILE", ".env"))
    last_failure = None
    last_email_failure = None

    def report_failure(event: str) -> None:
        nonlocal last_failure, last_email_failure
        if event != last_failure:
            last_failure = event if notify_failure(settings, event) else None
        if settings.notifications_enabled and event != last_email_failure:
            try:
                NotificationStore(settings.state_dir).enqueue(NotificationEvent(
                    event_id=f"runner_failed:{uuid4()}", kind="runner_failed",
                    occurred_at=datetime.now(timezone.utc), stage=event,
                ))
                last_email_failure = event
            except (OSError, sqlite3.Error):
                logger.error("Could not save runner failure notification; will retry.")

    while not stop.is_set():
        try:
            config = load_config(config_path)
        except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as error:
            retry_seconds = min(poll_seconds, 60)
            logger.error("Cannot load schedule %s: %s. Retrying in %s seconds.", config_path, error, retry_seconds)
            report_failure("schedule_config_error")
            stop.wait(retry_seconds)
            continue
        poll_seconds = config.poll_seconds
        for job in config.jobs:
            if job.enabled and poll_seconds >= (job.lead_minutes - job.min_lead_minutes) * 60:
                logger.warning(
                    "Polling interval may miss the start window for job %s; reduce poll_seconds.",
                    job.id,
                )
        if stop.is_set():
            break
        try:
            result = subprocess.run(
                [sys.executable, "-m", "cli.schedule", "--config", str(config_path)],
                check=False,
            )
        except OSError as error:
            logger.error("Could not start scheduler: %s", error)
            report_failure("scheduler_start_error")
        else:
            if result.returncode:
                logger.error("Scheduler exited with status %s; see the preceding error.", result.returncode)
                report_failure("scheduler_failed")
            else:
                last_failure = None
                last_email_failure = None
        stop.wait(poll_seconds)
    logger.info("Runner stopped.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Periodically run configured scheduling checks.")
    parser.add_argument("--config", type=Path, required=True, help="YAML schedule configuration.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    stop = Event()

    def request_stop(signum, frame) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    settings = Settings(_env_file=os.environ.get("DATAVIZ_ENV_FILE", ".env"))
    heartbeat = RunnerHeartbeat(settings.state_dir) if settings.notifications_enabled else nullcontext()
    with heartbeat:
        run_loop(args.config, stop, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
