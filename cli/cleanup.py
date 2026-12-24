import argparse
import os
from pathlib import Path

from config.cleanup import CleanupConfig, load_cleanup_config
from config.settings import Settings
from services.output_cleanup import OutputCleanupService


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview or delete eligible published scheduler output files.")
    parser.add_argument("--config", type=Path, help="Cleanup YAML file (default: config/cleanup.yaml if present).")
    parser.add_argument("--retention-days", type=int, help="Override the configured publication retention period.")
    parser.add_argument("--apply", action="store_true", help="Delete eligible files instead of previewing.")
    args = parser.parse_args()
    path = args.config or Path("config/cleanup.yaml")
    try:
        policy = load_cleanup_config(path)
    except FileNotFoundError:
        if args.config is not None or path.is_symlink():
            raise
        policy = CleanupConfig()
        print(f"No {path}; using built-in cleanup defaults.")
    else:
        print(f"Using cleanup configuration: {path}")
    if args.retention_days is not None:
        if args.retention_days < 0:
            parser.error("--retention-days must be nonnegative")
        policy = CleanupConfig.model_validate({**policy.model_dump(), "retention_days": args.retention_days})
    print(f"Cleanup mode: {policy.mode}; retention: {policy.retention_days} days.")
    settings = Settings(_env_file=os.environ.get("DATAVIZ_ENV_FILE", ".env"))
    OutputCleanupService(settings).run(retention_days=policy.retention_days, apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
