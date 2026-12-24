import argparse
import fcntl
import logging
import os
import signal
import smtplib
import sqlite3
from datetime import datetime, timezone
from threading import Event
from uuid import uuid4

from pydantic import ValidationError

from config.notifications import NotificationSettings
from config.settings import Settings
from services.notification_email import EmailNotifier
from services.notification_events import NotificationEvent
from services.notification_store import NotificationStore
from services.notification_worker import NotificationWorker

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deliver yt-studio notifications by email.")
    parser.add_argument("--test-email", action="store_true", help="Send one test email and exit.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        env_file = os.environ.get("DATAVIZ_ENV_FILE", ".env")
        settings = Settings(_env_file=env_file)
        if not settings.notifications_enabled:
            logger.error("Set NOTIFICATIONS_ENABLED=true to use the notifier.")
            return 1
        config = NotificationSettings(_env_file=env_file)
    except (OSError, ValidationError):
        logger.error("Invalid notification configuration; check SMTP settings.")
        return 1
    sender = EmailNotifier(config)
    if args.test_email:
        try:
            sender.send(NotificationEvent(
                event_id=f"test:{uuid4()}", kind="test", occurred_at=datetime.now(timezone.utc),
            ))
        except (smtplib.SMTPException, OSError, ValueError):
            logger.error("Could not send test email; check SMTP configuration and connectivity.")
            return 1
        logger.info("Test email accepted by the SMTP server.")
        return 0
    try:
        store = NotificationStore(settings.state_dir)
        with (settings.state_dir / "notifier.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                logger.error("Another notifier is already running for this state directory.")
                return 1
            worker = NotificationWorker(settings, config, store, sender)
            stop = Event()
            signal.signal(signal.SIGTERM, lambda *_: stop.set())
            signal.signal(signal.SIGINT, lambda *_: stop.set())
            while not stop.is_set():
                try:
                    worker.run_once()
                except (OSError, sqlite3.Error, ValueError):
                    logger.error("Notification check failed; will retry.")
                stop.wait(config.notification_poll_seconds)
    except (OSError, sqlite3.Error):
        logger.error("Could not initialize the notification store.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
