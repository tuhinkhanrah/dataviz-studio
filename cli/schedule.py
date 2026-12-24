import argparse
import json
import logging
import os
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from config.schedule import load_config
from config.settings import Settings
from services import scheduler

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and schedule configured videos.")
    parser.add_argument("--config", type=Path, required=True, help="YAML schedule configuration.")
    parser.add_argument("--dry-run", action="store_true", help="Show due slots without generating or uploading.")
    parser.add_argument("--status", action="store_true", help="Read upcoming slots and local upload status.")
    parser.add_argument("--days", type=int, help="Future days to show with --status (default: 7; maximum: 90).")
    parser.add_argument("--resolve-job", help="Job ID for a manually inspected, unfinished slot.")
    parser.add_argument("--resolve-date", type=date.fromisoformat, help="Slot's local date (YYYY-MM-DD).")
    parser.add_argument("--approve-job", help="Job ID for a reviewed private video.")
    parser.add_argument("--approve-date", type=date.fromisoformat, help="Reviewed slot's local date (YYYY-MM-DD).")
    parser.add_argument(
        "--confirm-approval", action="store_true",
        help="Approve the reviewed video and schedule it for its configured publication time.",
    )
    parser.add_argument(
        "--confirm-skip", action="store_true",
        help="Mark the slot skipped; does not change any existing YouTube video or schedule.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    settings = Settings(_env_file=os.environ.get("DATAVIZ_ENV_FILE", ".env"))
    if args.status:
        if (args.dry_run or args.resolve_job or args.resolve_date or args.confirm_skip
                or args.approve_job or args.approve_date or args.confirm_approval):
            parser.error("--status cannot be combined with --dry-run or slot recovery.")
        if args.days is not None and not 1 <= args.days <= 90:
            parser.error("--days must be between 1 and 90.")
        print(json.dumps(
            scheduler.status_report(config, settings.state_dir, datetime.now(timezone.utc), args.days or 7),
            indent=2,
        ))
        return 0
    if args.days is not None:
        parser.error("--days requires --status.")
    if args.approve_job or args.approve_date or args.confirm_approval:
        if (args.dry_run or args.resolve_job or args.resolve_date or args.confirm_skip
                or not (args.approve_job and args.approve_date and args.confirm_approval)):
            parser.error("--approve-job, --approve-date and --confirm-approval must be used together without recovery or --dry-run.")
        selected = next((job for job in config.jobs if job.id == args.approve_job), None)
        if selected is None:
            parser.error("The requested job ID is not in the schedule configuration.")
        scheduler.ScheduledReview(selected, settings).approve(args.approve_date)
        return 0
    if args.resolve_job or args.resolve_date or args.confirm_skip:
        if args.dry_run or not (args.resolve_job and args.resolve_date and args.confirm_skip):
            parser.error("--resolve-job, --resolve-date and --confirm-skip must be used together without --dry-run.")
        selected = next((job for job in config.jobs if job.id == args.resolve_job), None)
        if selected is None:
            parser.error("The requested job ID is not in the schedule configuration.")
        scheduler.resolve_slot(selected, args.resolve_date, settings)
        return 0
    now = datetime.now(timezone.utc)
    due_count = 0
    for job in config.jobs:
        if not job.enabled:
            continue
        if not args.dry_run:
            scheduler.reconcile_pending_schedules(job, settings, now)
        slot = scheduler.due_slot(job, now)
        if slot is None:
            continue
        due_count += 1
        logger.info("Due job %s: %s", job.id, slot.astimezone(ZoneInfo(job.timezone)).isoformat())
        if not args.dry_run:
            scheduler.run_slot(job, slot, settings)
    if not due_count:
        logger.info("No enabled schedule slots are due.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
