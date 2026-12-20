import argparse
import logging
from pathlib import Path

from config.settings import Settings
from niches.factory import NicheFactory
from niches.story_niche import ScienceSpaceStoryNiche, StoryNiche
from pipeline.orchestrator import VideoPipeline
from pipeline.story_pipeline import StoryPipeline
from services.story_upload import upload_story_outputs
from services.youtube_publisher import YouTubePublisher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate data-driven or storytelling videos and vertical Shorts."
    )
    niche_group = parser.add_mutually_exclusive_group(required=True)
    niche_group.add_argument(
        "niche",
        nargs="?",
        choices=NicheFactory.names(),
        help="Channel to generate.",
    )
    niche_group.add_argument(
        "--niche",
        dest="niche_option",
        choices=NicheFactory.names(),
        help="Channel to generate (alternative to the positional argument).",
    )
    parser.add_argument(
        "--format",
        choices=("all", "long", "short"),
        default="all",
        help="Generate both formats (default), only long-form, or only a Short.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="OUTPUT_DIR",
        help="Resume an incomplete run using saved media and the original format.",
    )
    parser.add_argument(
        "--motion", action="store_true",
        help="Add a subtle zoom to scene images (increases encoding time).",
    )
    parser.add_argument(
        "--burn-captions", action="store_true",
        help="Burn approximate subtitles into the video (requires FFmpeg libass).",
    )
    parser.add_argument(
        "--allow-paid-video", action="store_true",
        help="Explicitly allow billable AI video generation.",
    )
    parser.add_argument(
        "--ai-video", action="store_true",
        help="Use generated video instead of charts for a data niche (requires --allow-paid-video).",
    )
    parser.add_argument(
        "--chart-mode", choices=("chart-only", "split", "ai-generated", "timed-overlay"),
        help="Select an economics or tech_sec chart mode; all except chart-only require --ai-video.",
    )
    parser.add_argument(
        "--native-audio", action="store_true",
        help="Use generated clip audio instead of Edge TTS (requires AI video).",
    )
    parser.add_argument(
        "--continuous-video", action="store_true",
        help="Extend Gemini video sequences over TTS narration (requires paid AI video).",
    )
    parser.add_argument(
        "--max-video-clips", type=int, default=31,
        help="Maximum generated clips per AI video run (default: 31).",
    )
    parser.add_argument(
        "--upload-private", action="store_true",
        help="Upload completed storytelling videos privately with synthetic-media disclosure.",
    )
    parser.add_argument(
        "--story-category", metavar="CATEGORY",
        help="Select an available category within a storytelling niche.",
    )
    parser.add_argument(
        "--space-stories", action="store_true",
        help="Use the opt-in science_space storytelling catalog instead of data charts.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = Settings()
    if args.motion:
        settings.video_motion = True
    if args.burn_captions:
        settings.burn_captions = True
    niche_name = args.niche or args.niche_option
    if args.space_stories:
        if niche_name != "science_space" or args.ai_video or args.motion:
            raise ValueError("--space-stories requires science_space, without --ai-video or --motion.")
        niche = ScienceSpaceStoryNiche(settings)
    else:
        niche = NicheFactory.create(niche_name, settings)
    if args.continuous_video and args.native_audio:
        raise ValueError("--continuous-video currently requires TTS, not --native-audio.")
    if args.chart_mode and (isinstance(niche, StoryNiche) or niche_name not in {"economics", "tech_sec"}):
        raise ValueError("--chart-mode is supported only for economics and tech_sec.")
    if args.chart_mode == "chart-only" and args.ai_video:
        raise ValueError("--chart-mode chart-only cannot be combined with --ai-video.")
    if args.chart_mode in ("split", "ai-generated", "timed-overlay") and (
        not args.ai_video or args.native_audio or args.continuous_video
    ):
        raise ValueError("This --chart-mode requires --ai-video and TTS, without --continuous-video.")
    if isinstance(niche, StoryNiche):
        if not args.allow_paid_video:
            raise ValueError("Storytelling video generation is billable; pass --allow-paid-video to proceed.")
        niche.category_topic_ids(args.story_category)
        publisher = YouTubePublisher.authorize(settings, niche.name) if args.upload_private else None
        outputs = StoryPipeline(niche, settings).run(
            video_format=args.format, resume_dir=args.resume,
            max_video_clips=args.max_video_clips, category=args.story_category,
            native_audio=args.native_audio,
            **({"continuous_video": True} if args.continuous_video else {}),
        )
        if publisher is not None:
            for name, video_id in upload_story_outputs(publisher, niche.name, outputs).items():
                logging.info("Uploaded %s privately: https://youtu.be/%s", name, video_id)
    else:
        if args.story_category is not None:
            raise ValueError("--story-category is supported for storytelling niches only.")
        if args.upload_private:
            raise ValueError("--upload-private is supported for storytelling niches only.")
        if args.ai_video and not args.allow_paid_video:
            raise ValueError("AI video generation is billable; pass --allow-paid-video to proceed.")
        if args.native_audio and not args.ai_video:
            raise ValueError("--native-audio requires --ai-video for data niches.")
        if args.continuous_video and not args.ai_video:
            raise ValueError("--continuous-video requires --ai-video for data niches.")
        outputs = VideoPipeline(niche, settings).run(
            video_format=args.format, resume_dir=args.resume, ai_video=args.ai_video,
            max_video_clips=args.max_video_clips, native_audio=args.native_audio,
            **({"continuous_video": True} if args.continuous_video else {}),
            **({"chart_mode": args.chart_mode} if args.chart_mode else {}),
        )
    for name, path in outputs.items():
        logging.info("Created %s: %s", name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
