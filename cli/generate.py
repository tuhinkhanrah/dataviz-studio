import argparse
import logging
from pathlib import Path

from config.settings import Settings
from core.niche_policy import DATA_NICHES, behavior_for
from niches.factory import NicheFactory
from niches.story_niche import ScienceSpaceStoryNiche, StoryNiche
from pipeline.orchestrator import VideoPipeline
from pipeline.story_pipeline import StoryPipeline
from services.continuous_video import validate_max_slowdown
from services.story_duration import validate_story_durations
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
        "--short-duration", type=int, metavar="SECONDS",
        help="Target storytelling Short duration in seconds (1–60; default uses legacy timing).",
    )
    parser.add_argument(
        "--long-duration", type=int, metavar="SECONDS",
        help="Target storytelling long-form duration in seconds (at least 120; default uses legacy timing).",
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
        help="Add a subtle zoom to scenes (increases encoding time).",
    )
    captions = parser.add_mutually_exclusive_group()
    captions.add_argument(
        "--burn-captions", action="store_true", default=None,
        help="Burn subtitles into the video (requires FFmpeg libass).",
    )
    captions.add_argument(
        "--no-burn-captions", dest="burn_captions", action="store_false",
        help="Keep subtitles separate instead of burning them into the video.",
    )
    parser.add_argument(
        "--allow-paid-video", action="store_true",
        help="Explicitly allow billable AI video generation.",
    )
    parser.add_argument(
        "--visual-mode", choices=("video", "images", "hybrid"), default="video",
        help="AI video (default), still images, or hybrid visuals.",
    )
    parser.add_argument(
        "--allow-paid-images", action="store_true",
        help="Explicitly allow billable AI scene image generation.",
    )
    parser.add_argument(
        "--max-images", type=int, default=31,
        help="Maximum generated scene images per run (default: 31).",
    )
    parser.add_argument(
        "--ai-video", action="store_true",
        help="Compatibility flag for AI video mode.",
    )
    parser.add_argument(
        "--chart-mode", choices=("ai-generated", "timed-overlay"),
        help="Select a data-niche chart treatment over visuals.",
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
        "--time-lapse", action="store_true",
        help="Create an opt-in continuous historical time-lapse for a supported story niche.",
    )
    parser.add_argument(
        "--audio-mode", choices=("narration", "music", "narration-music", "none"), default="narration",
        help="Time-lapse audio: narration, music only, both, or silence.",
    )
    parser.add_argument(
        "--music-file", type=Path,
        help="Local music file with suitable rights; required for music audio modes.",
    )
    parser.add_argument(
        "--continuous-video-max-slowdown", type=float, default=1.0,
        help="Maximum continuous-video duration multiplier (default: 1.0, no slowdown).",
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
    validate_max_slowdown(args.continuous_video_max_slowdown, continuous_video=args.continuous_video)
    if args.motion:
        settings.video_motion = True
    if args.burn_captions is not None:
        settings.burn_captions = args.burn_captions
    elif args.visual_mode in ("images", "hybrid"):
        settings.burn_captions = True
    if args.audio_mode in ("music", "none"):
        if args.burn_captions:
            raise ValueError("Time-lapse without narration cannot burn narration captions.")
        settings.burn_captions = False
    niche_name = args.niche or args.niche_option
    if behavior_for(niche_name) == "city_timeline" and args.format != "short":
        raise ValueError("City Time Machine requires --format short.")
    if args.space_stories:
        if niche_name != "science_space":
            raise ValueError("--space-stories requires science_space.")
        if args.motion and args.visual_mode == "video":
            raise ValueError("--space-stories in video mode requires no --motion.")
        niche = ScienceSpaceStoryNiche(settings)
    else:
        niche = NicheFactory.create(niche_name, settings)
    if (args.time_lapse or args.audio_mode != "narration" or args.music_file is not None) and not isinstance(niche, StoryNiche):
        raise ValueError("Time-lapse and music modes require a storytelling niche.")
    if args.continuous_video and args.native_audio:
        raise ValueError("--continuous-video currently requires TTS, not --native-audio.")
    if args.chart_mode and (isinstance(niche, StoryNiche) or niche_name not in DATA_NICHES):
        raise ValueError("--chart-mode is supported only for data niches.")
    if args.chart_mode in ("ai-generated", "timed-overlay") and (
        args.native_audio or args.continuous_video
    ):
        raise ValueError("This --chart-mode requires TTS, without --continuous-video.")
    if args.short_duration is not None or args.long_duration is not None:
        if not isinstance(niche, StoryNiche):
            raise ValueError("Duration targets are supported only for storytelling niches.")
        if args.native_audio:
            raise ValueError("Duration targets require TTS, not --native-audio.")
        validate_story_durations(args.format, args.short_duration, args.long_duration)
    if args.visual_mode in ("video", "hybrid") and not args.allow_paid_video:
        raise ValueError("AI video generation is billable; pass --allow-paid-video to proceed.")
    if args.visual_mode in ("images", "hybrid"):
        if not isinstance(niche, StoryNiche) and niche_name not in DATA_NICHES:
            raise ValueError("Image and hybrid modes require a supported data or storytelling niche.")
        if not args.allow_paid_images:
            raise ValueError("Image generation is billable; pass --allow-paid-images to proceed.")
        if args.native_audio or args.continuous_video or args.ai_video:
            raise ValueError("Image and hybrid modes cannot be combined with video-only options.")
        if args.max_images < 1:
            raise ValueError("--max-images must be positive.")
        if not isinstance(niche, StoryNiche) and args.chart_mode == "ai-generated":
            raise ValueError("AI-generated charts require video mode.")
    if isinstance(niche, StoryNiche):
        niche.category_topic_ids(args.story_category)
        publisher = YouTubePublisher.authorize(settings, niche.name) if args.upload_private else None
        outputs = StoryPipeline(niche, settings).run(
            video_format=args.format, resume_dir=args.resume,
            max_video_clips=args.max_video_clips, category=args.story_category,
            native_audio=args.native_audio,
            **({"time_lapse": True, "audio_mode": args.audio_mode, "music_file": args.music_file}
               if args.time_lapse else
               {"audio_mode": args.audio_mode, "music_file": args.music_file}
               if args.audio_mode != "narration" or args.music_file is not None else {}),
            **({"short_duration": args.short_duration} if args.short_duration is not None else {}),
            **({"long_duration": args.long_duration} if args.long_duration is not None else {}),
            **({"visual_mode": args.visual_mode, "allow_paid_images": True, "max_images": args.max_images}
               if args.visual_mode in ("images", "hybrid") else {}),
            **({"allow_paid_video": True} if args.visual_mode == "hybrid" or args.time_lapse else {}),
            **({"continuous_video": True} if args.continuous_video else {}),
            **({"continuous_video_max_slowdown": args.continuous_video_max_slowdown}
               if args.continuous_video else {}),
        )
        if publisher is not None:
            for name, video_id in upload_story_outputs(publisher, niche.name, outputs).items():
                logging.info("Uploaded %s privately: https://youtu.be/%s", name, video_id)
    else:
        if args.story_category is not None:
            raise ValueError("--story-category is supported for storytelling niches only.")
        if args.upload_private:
            raise ValueError("--upload-private is supported for storytelling niches only.")
        outputs = VideoPipeline(niche, settings).run(
            video_format=args.format, resume_dir=args.resume, ai_video=args.visual_mode != "images",
            max_video_clips=args.max_video_clips, native_audio=args.native_audio,
            **({"visual_mode": args.visual_mode, "allow_paid_images": True, "max_images": args.max_images}
               if args.visual_mode in ("images", "hybrid") else {}),
            **({"allow_paid_video": True} if args.visual_mode == "hybrid" else {}),
            **({"continuous_video": True} if args.continuous_video else {}),
            **({"continuous_video_max_slowdown": args.continuous_video_max_slowdown}
               if args.continuous_video else {}),
            **({"chart_mode": args.chart_mode} if args.chart_mode else {}),
        )
    for name, path in outputs.items():
        logging.info("Created %s: %s", name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
