import re
import smtplib
import ssl
from email.message import EmailMessage

from config.notifications import NotificationSettings
from services.notification_events import NotificationEvent


class EmailNotifier:
    def __init__(self, settings: NotificationSettings):
        self.settings = settings

    def send(self, event: NotificationEvent) -> None:
        settings = self.settings
        message = EmailMessage()
        message["From"] = settings.smtp_from
        message["To"] = settings.smtp_to
        message["Subject"] = f"yt-studio: {event.kind.replace('_', ' ')}"
        lines = [f"Event: {event.kind}", f"Time: {event.occurred_at.isoformat()}"]
        for label, value in (
            ("Job", event.job_id), ("Niche", event.niche), ("Stage", event.stage),
            ("Scheduled time", event.publish_at.isoformat() if event.publish_at else None),
        ):
            if value:
                lines.append(f"{label}: {value}")
        if event.video_id:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", event.video_id):
                raise ValueError("Invalid video ID in notification.")
            lines.append(f"Video: https://youtu.be/{event.video_id}")
        details = {
            "uploaded": "The upload is private; scheduling has not necessarily completed.",
            "scheduled": "YouTube confirmed the scheduled publication time; the video is not necessarily public yet.",
            "published": "YouTube confirmed the video is public.",
            "publication_unconfirmed": "YouTube did not confirm publication within seven days; inspect the video in YouTube Studio.",
            "job_failed": "Inspect the job state and logs before resolving or retrying the slot.",
            "runner_failed": "Inspect the runner and scheduler logs.",
            "runner_stopped": "The runner heartbeat is missing or stopped; check whether this was intentional.",
            "test": "This is a test of yt-studio email notifications.",
        }
        lines.extend(("", details[event.kind]))
        message.set_content("\n".join(lines))
        context = ssl.create_default_context()
        if settings.smtp_security == "tls":
            client = smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=20, context=context)
        else:
            client = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20)
        with client:
            if settings.smtp_security == "starttls":
                client.starttls(context=context)
            client.login(settings.smtp_username, settings.smtp_password.get_secret_value())
            client.send_message(message)
