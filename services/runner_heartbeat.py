import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread

logger = logging.getLogger(__name__)


class RunnerHeartbeat:
    def __init__(self, state_dir: Path, interval: int = 30):
        self.path = state_dir / "runner-heartbeat.json"
        self.interval = interval
        self.stop = Event()
        self.thread = Thread(target=self._run, daemon=True)

    def _write(self, stopped: bool) -> None:
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as file:
                temporary = Path(file.name)
                json.dump({"observed_at": datetime.now(timezone.utc).isoformat(), "stopped": stopped}, file)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(self.path)
        except OSError:
            logger.error("Could not write runner heartbeat.")
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    logger.error("Could not remove temporary runner heartbeat.")

    def _run(self) -> None:
        while not self.stop.wait(self.interval):
            self._write(False)

    def __enter__(self) -> "RunnerHeartbeat":
        self._write(False)
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop.set()
        self.thread.join()
        self._write(True)
