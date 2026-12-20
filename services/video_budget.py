import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path


class VideoBudgetExceeded(ValueError):
    pass


def reserve_video_cost(
    state_dir: Path, *, model: str, seconds: int, price: Decimal, limit: Decimal,
) -> None:
    """Reserve an estimated charge before sending a request, including uncertain failures."""
    if seconds < 1:
        raise ValueError("Estimated video output duration must be positive.")
    state_dir.mkdir(parents=True, exist_ok=True)
    charge = price * seconds
    with sqlite3.connect(state_dir / "video_budget.sqlite3", timeout=30) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS reservations "
            "(created_at TEXT NOT NULL, month TEXT NOT NULL, model TEXT NOT NULL, "
            "seconds INTEGER NOT NULL, amount_usd TEXT NOT NULL)"
        )
        db.execute("BEGIN IMMEDIATE")
        now = datetime.now(timezone.utc)
        month = now.strftime("%Y-%m")
        previous = sum(
            (Decimal(row[0]) for row in db.execute(
                "SELECT amount_usd FROM reservations WHERE month = ?", (month,),
            )),
            Decimal(0),
        )
        if previous + charge > limit:
            raise VideoBudgetExceeded(
                f"Estimated video output budget exceeded for {month}: "
                f"reserved ${previous}, next request ${charge}, limit ${limit}."
            )
        db.execute(
            "INSERT INTO reservations VALUES (?, ?, ?, ?, ?)",
            (now.isoformat(), month, model, seconds, str(charge)),
        )


def video_budget_summary(state_dir: Path, now: datetime) -> dict:
    path = state_dir / "video_budget.sqlite3"
    month = now.astimezone(timezone.utc).strftime("%Y-%m")
    if not path.exists():
        return {"month_utc": month, "ledger_present": False, "estimated_reserved_usd": "0"}
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        total = sum(
            (Decimal(row[0]) for row in db.execute(
                "SELECT amount_usd FROM reservations WHERE month = ?", (month,),
            )),
            Decimal(0),
        )
    return {"month_utc": month, "ledger_present": True, "estimated_reserved_usd": str(total)}
