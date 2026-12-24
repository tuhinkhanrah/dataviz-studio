import argparse
import logging
import os
from pathlib import Path

from config.settings import Settings
from niches.factory import NicheFactory
from niches.story_niche import ScienceSpaceStoryNiche, StoryNiche
from services.storyboard import StoryboardRenderer, draft_story, prepare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and render a reviewed long-form storyboard.")
    commands = parser.add_subparsers(dest="command", required=True)
    draft = commands.add_parser("draft", help="Research a story and generate a long-form script.")
    draft.add_argument("--niche", required=True, choices=NicheFactory.names())
    draft.add_argument("--category", help="Optional story catalog category.")
    draft.add_argument("--space-stories", action="store_true", help="Use the science_space storytelling catalog.")
    draft.add_argument("--output", required=True, type=Path, help="New draft directory.")
    draft.add_argument("--allow-paid-text", action="store_true", help="Explicitly allow billable script generation.")
    plan = commands.add_parser("plan", help="Create narration and an editable shot plan.")
    plan.add_argument("--script", required=True, type=Path, help="Existing script_blueprint.json.")
    plan.add_argument("--characters", required=True, type=Path, help="Character descriptions JSON.")
    plan.add_argument("--niche", required=True, help="Niche used to choose the Edge TTS voice.")
    plan.add_argument("--output", required=True, type=Path, help="New output directory.")
    render = commands.add_parser("render", help="Render a manually reviewed shot plan.")
    render.add_argument("--output", required=True, type=Path)
    render.add_argument("--max-video-clips", required=True, type=int, help="Maximum video requests for the whole plan.")
    render.add_argument("--allow-paid-video", action="store_true", help="Explicitly allow billable video requests.")
    render.add_argument("--max-character-images", type=int, default=0,
                        help="Maximum generated character references for the plan.")
    render.add_argument("--allow-paid-character-images", action="store_true",
                        help="Explicitly allow billable character reference generation.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings(_env_file=os.environ.get("DATAVIZ_ENV_FILE", ".env"))
    if args.command == "draft":
        if not args.allow_paid_text:
            raise ValueError("Script generation may be billable; pass --allow-paid-text to proceed.")
        if args.space_stories and args.niche != "science_space":
            raise ValueError("--space-stories requires the science_space niche.")
        niche = ScienceSpaceStoryNiche(settings) if args.space_stories else NicheFactory.create(args.niche, settings)
        if not isinstance(niche, StoryNiche):
            raise ValueError("Drafting supports storytelling niches; use --space-stories for science_space.")
        path = draft_story(niche, settings, args.output, category=args.category)
        logging.info("Review the research and draft script: %s", path)
    elif args.command == "plan":
        path = prepare(args.script, args.characters, args.output, args.niche, settings)
        logging.info("Review and edit the shot plan before rendering: %s", path)
    else:
        if not args.allow_paid_video:
            raise ValueError("Video generation may be billable; pass --allow-paid-video to proceed.")
        if settings.video_motion:
            raise ValueError("Disable VIDEO_MOTION for storyboard rendering.")
        outputs = StoryboardRenderer(settings).render(
            args.output, max_videos=args.max_video_clips, allow_video=args.allow_paid_video,
            max_character_images=args.max_character_images,
            allow_character_images=args.allow_paid_character_images,
        )
        for name, path in outputs.items():
            logging.info("Created %s: %s", name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
