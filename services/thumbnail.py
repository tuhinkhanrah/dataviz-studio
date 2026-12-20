from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from textwrap import fill

from matplotlib import image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from core.models import ScriptBlueprint, VideoFormat


def create_thumbnail(
    run_dir: Path, video_format: VideoFormat, *, video_path: Path | None = None,
) -> Path:
    blueprint = ScriptBlueprint.model_validate_json(
        (run_dir / "script_blueprint.json").read_text(encoding="utf-8")
    )
    if video_path is None:
        chart = run_dir / "charts" / f"scene_{blueprint.short_scene_index + 1:02d}.png"
        if not chart.is_file():
            raise FileNotFoundError(f"Cannot create thumbnail: chart not found: {chart}")
        source = image.imread(chart)
    else:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is required to create a video thumbnail.")
        try:
            frame = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", "1",
                 "-i", str(video_path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                check=True, capture_output=True, timeout=60,
            )
        except subprocess.CalledProcessError as error:
            details = error.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Cannot extract a thumbnail frame from {video_path}: {details}") from error
        if not frame.stdout:
            raise RuntimeError(f"Cannot extract a thumbnail frame from {video_path}.")
        source = image.imread(BytesIO(frame.stdout), format="png")

    vertical = video_format == "short"
    figure = Figure(figsize=(10.8, 19.2) if vertical else (12.8, 7.2), dpi=100)
    FigureCanvasAgg(figure)
    figure.patch.set_facecolor("#0D1117")
    axis = figure.add_axes([0.04, 0.03, 0.92, 0.71 if vertical else 0.66])
    axis.imshow(source)
    axis.axis("off")
    title = figure.text(
        0.5, 0.87 if vertical else 0.86,
        fill(blueprint.title, width=23 if vertical else 38, break_on_hyphens=False),
        ha="center", va="center", color="white",
        fontsize=31 if vertical else 27, fontweight="bold", parse_math=False,
    )
    figure.canvas.draw()
    bounds = title.get_window_extent()
    width, height = figure.canvas.get_width_height()
    max_height = height * (0.24 if vertical else 0.26)
    scale = min(1.0, width * 0.9 / bounds.width, max_height / bounds.height)
    title.set_fontsize(title.get_fontsize() * scale)
    destination = run_dir / "thumbnail.png"
    figure.savefig(destination, dpi=100, facecolor=figure.get_facecolor())
    return destination
