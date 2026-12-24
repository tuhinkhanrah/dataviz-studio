# yt-studio

Generate data-led YouTube videos from economic indicators, SEC filings, and NASA
exoplanet data. Story channels cover mythology, world
history, city history, engineering, business history, food history, nostalgia, and six nature
topics. Generated scene visuals can use AI video or supported still-image modes.
Python fetches and calculates the data, Gemini writes a sourced scene-by-scene
script, Edge TTS normally creates narration, Matplotlib renders charts, and
FFmpeg builds a landscape video, subtitles, and a vertical Short.

Data and storytelling jobs support video, image, and hybrid visuals. Data jobs
can include locally rendered charts. Manual upload commands can accept existing
media; the software cannot verify its provenance.

## Channel name ideas

Econ Charted is the chosen economics channel name. **BigTechLedger** is the
created `tech_sec` channel. **The Beautiful Days** (`@TheBeautifulDays`) is the
chosen name for the US and European 1950s–1990s nostalgia channel. Its handle
availability is unverified. The other names are ideas, not confirmed channels;
check handle availability before choosing one.

| Niche | Possible names |
| --- | --- |
| `economics` | Econ Charted, US Macro Pulse, Rate & Rent, America by the Numbers |
| `tech_sec` | BigTechLedger, Tech Ledger, SEC Decoded, Filing Signals, Tech by the Numbers |
| `science_space` | Cosmos Charted, Exoplanets Charted, Orbital Data, Space by Numbers, Deep Space Ledger, Worlds by the Numbers |
| `nostalgia` | The Beautiful Days, The Analog Years, Days We Forgot, Old Town Days, Faded Decades, Main Street Memories, Front Porch Stories, Back Then Stories, Simple Times Atlas |
| `mythology` | Mythos Atlas, World of Myths, Legends Unbound, Pantheon Stories |
| `world_history` | Chronicle Atlas, Echoes of Nations, History Uncharted, Past in Focus |
| `city_history` | Cities Through Time, Urban Origins, Stone & Skyline, City Chronicles |
| `city_time_machine` | City Time Machine |
| `civilizations_through_time` | Civilization Time Machine |
| `port_time_machine` | Port Time Machine |
| `engineering` | Blueprint Atlas, Built by Numbers, Steel & Scale |
| `business_history` | Empire Ledger, Brand Atlas, Corporate Chronicles |
| `food_history` | Flavor Atlas, Table Through Time, Origins on a Plate, Food Chronicle, Taste Ledger |
| `world_land_animals` | Wild Earth Atlas, Land Animal Stories, Wild Lives |
| `world_aquatic_animals` | Ocean Life Atlas, Aquatic Lives, Waterworld Wildlife |
| `world_trees` | Tree Atlas, Trees of Earth, Forest Stories |
| `world_birds` | Bird Atlas, Wings of Earth, Birdlife Stories |
| `world_flowers` | Flower Atlas, Blooms of Earth, Wildflower Stories |
| `world_insects` | Insect Curiosities, Hidden Insect World, Unusual Insect Atlas |

Original AI-generated icon concepts for some existing niches are in
[`branding/channel-logos/`](branding/channel-logos/). Review each at avatar size
and check for conflicting branding before uploading it in YouTube Studio.
Channel names and handles other than those chosen above remain suggestions.
Matching AI-generated banner concepts are in
[`branding/channel-banners/`](branding/channel-banners/). The 2560×1440 JPEGs
were upscaled from smaller images; preview their crops on different devices and
review the artwork before uploading. Unnamed banners can be customized after
the channel names are chosen.

## Requirements

- Python 3.11 or newer
- FFmpeg and `ffprobe` on `PATH`
- A FRED API key for the `economics` channel
- A Gemini API key for script generation
- A real contact email in `SEC_USER_AGENT` for SEC EDGAR requests

On supported Linux (apt) or macOS (Homebrew), run `./setup.sh` to install
system/Python dependencies and create `.venv`. The script preserves an existing
`.env`. To install manually, install FFmpeg separately and create the Python
environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.txt
```

`requirements.in` lists direct dependencies; `requirements.txt` is a
hash-locked, cross-platform resolution used by setup, Docker, and CI. To update
it, install `uv` and run
`uv pip compile --universal --python-version 3.11 --generate-hashes requirements.in -o requirements.txt`,
then run the tests. CI tests Python 3.11 and 3.14 with FFmpeg; it does not
perform paid generation or verify live integrations.

After both test jobs pass, a default-branch push or manual CI run on the default
branch will build the Docker image and publish `latest` and
`sha-<full-commit-sha>` tags to `ghcr.io/<owner>/<repository>` (lowercase).
Pull requests do not publish images. Publishing uses `GITHUB_TOKEN` with
package-write permission; check repository and package settings if it fails.
New packages may be private: review package visibility and authenticate with
GHCR when pulling a private image.

Replace the placeholders in `.env` with your own values:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
FRED_API_KEY=your_fred_api_key
SEC_USER_AGENT=DataVizStudio name@example.com
DEFAULT_VOICE=en-US-AndrewNeural
OUTPUT_BASE_DIR=output
STATE_DIR=state
```

Get a FRED key from [FRED API key management](https://fredaccount.stlouisfed.org/apikeys).
The SEC User-Agent is an application identifier, not a credential; use an email
address that you control. Keep `.env` private; it is ignored by Git.

`GEMINI_MODEL` selects the script-writing text model (default
`gemini-4-hydrogen`); it must support `generateContent` structured output.
`GEMINI_VIDEO_MODEL` independently selects the video model (default
`gemini-omni-1.2-flash`). Do not use the Interactions-only Omni video model as
`GEMINI_MODEL`. Environment variables take precedence over `.env`; model access
depends on your account.

### Narration voices

Set `voice` in the niche's plugin file under
[`config/builtin_niches/`](config/builtin_niches/) or
[`config/custom_niches/`](config/custom_niches/). A null voice uses `DEFAULT_VOICE`.
Optionally add overrides to [`config/voices.yaml`](config/voices.yaml), or set
`VOICE_CONFIG_FILE` to another YAML file with a `voices` mapping. An unreadable
or invalid voice configuration stops generation.
Restart the CLI or runner after changing plugins. Check available voice IDs with:

```bash
python -m edge_tts --list-voices
```

New pipeline instances read the configuration before starting work. A saved
run records its Edge TTS voice; restore that voice in the configuration to
resume it. Older runs without voice metadata can reuse complete narration, but
cannot regenerate partially saved narration because its original voice is
unknown. If an older run has no saved narration, the current voice is recorded
before generation resumes. These settings do not affect `--native-audio`.

Docker mounts `config/` into the scheduler container. An existing container
also needs an image containing the updated pipeline code; rebuilding and
recreating it can start enabled scheduled jobs, so review the schedule first.
For an alternate file in Docker, use a path accessible inside the container.

`GEMINI_API_KEY` authenticates script generation. Optionally set
`GEMINI_VIDEO_API_KEY` to use a different key for video generation; when it is
unset or blank, video uses `GEMINI_API_KEY`. For example:

```dotenv
GEMINI_API_KEY=your_text_project_key
GEMINI_VIDEO_API_KEY=your_video_project_key
```

Different keys do not by themselves guarantee separate quotas or billing:
check each key's project, tier, model access and current pricing. For continuous
video resumes, use a video key with access to the original interactions.

Activate the environment if it is not already active:

```bash
source .venv/bin/activate
```

Run the `python -m cli.*` commands from the repository root. They replace the
former root-level script commands; update any existing cron jobs or scripts.

Generate a video:

```bash
python -m cli.generate --niche economics --format short --allow-paid-video
python -m cli.generate --niche tech_sec --format long --allow-paid-video
python -m cli.generate --niche science_space --format short --allow-paid-video
python -m cli.generate --niche economics --format all --allow-paid-video
```

The positional form `python -m cli.generate economics --allow-paid-video` is also supported and defaults
to `--format all`. `long` creates only the landscape video; `short` creates
only a multi-scene vertical Short; `all` creates both and uses the marked
highlight scene for the Short.

### Main command options

| Option | Meaning |
| --- | --- |
| `niche` or `--niche NICHE` | Select the channel; use one form. |
| `--format {all,long,short}` | Output format; default `all`. |
| `--short-duration SECONDS` | Storytelling Short target, 1–60 seconds; omit for legacy timing. |
| `--long-duration SECONDS` | Storytelling long-form target, at least 120 seconds; omit for legacy timing. |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | Logging verbosity; default `INFO`. |
| `--resume OUTPUT_DIR` | Resume the saved run with its original settings. |
| `--motion` | Add a gentle zoom during scene encoding. |
| `--burn-captions` | Burn subtitles into the output; enabled by default for image and hybrid modes. |
| `--no-burn-captions` | Keep subtitles separate instead of burning them into the output. |
| `--visual-mode {video,images,hybrid}` | Visual mode for all data and storytelling niches; default `video`. |
| `--allow-paid-video` | Authorize billable video generation. |
| `--allow-paid-images` | Authorize billable scene-image generation. |
| `--max-images N` | Maximum scene-image requests per run; default 31. |
| `--ai-video` | Compatibility flag for video mode. |
| `--chart-mode {ai-generated,timed-overlay}` | Data-niche chart treatment. |
| `--native-audio` | Use generated video audio instead of TTS. |
| `--continuous-video` | Extend Gemini video over TTS narration. |
| `--continuous-video-max-slowdown N` | Maximum duration multiplier for continuous footage; default 1.0. |
| `--time-lapse` | Opt into a continuous historical Short for a supported story niche. |
| `--audio-mode {narration,music,narration-music,none}` | Time-lapse audio; default narration. |
| `--music-file PATH` | Local music track for a time-lapse music mode. |
| `--max-video-clips N` | Maximum video requests per run; default 31. |
| `--upload-private` | Upload storytelling outputs privately. |
| `--story-category CATEGORY` | Restrict storytelling to a supported category. |
| `--space-stories` | Use the science-space storytelling catalog. |
| `-h`, `--help` | Show command help. |

### Storytelling visual modes and durations

#### City Time Machine

Create a vertical Short showing a city's evolution through 8–12 dated,
AI-generated stills, with narration, gentle motion and crossfades:

```bash
python -m cli.generate city_time_machine --format short --visual-mode images \
  --short-duration 60 --allow-paid-images --max-images 12 --motion
```

Use `--story-category india` to select from the Indian cities, or filter by
`africa`, `asia`, `europe`, `north_america`, `south_america`, or `oceania`.
Use `--story-category ruined_cities` for historical archaeological sites.
These timelines should end with the documented modern remains, not an invented
modern city. Some sites are in or near places that are still inhabited.

This niche supports Shorts in `images`, `video` and `hybrid` modes; video and
hybrid require `--allow-paid-video`, and hybrid also requires
`--allow-paid-images`. In image mode motion is enabled automatically.
Each image-mode scene requires one billable image request (image charges are separate from
the video budget). Later images use the first image as a viewpoint reference;
continuity is approximate, not guaranteed. Interrupted requests are not silently
retried: inspect the saved request markers and provider billing before taking
any manual recovery action.

Dates must appear explicitly in the retrieved source, include at least three
distinct years and end in 1900 CE or later. Some sources lack enough usable
dates, so generation may stop rather than invent them. A matching year alone
does not establish that a scene, building or claim is historically accurate.
Review the source, narration, dates and images yourself before publication and
disclose the AI-generated reconstructions as appropriate. The disabled scheduler
example is for configuration only; enabling it schedules publication without
manual review.

City Time Machine is a city timeline, not a configured “Guess the City” format.

#### Civilization Time Machine

The `civilizations_through_time` niche presents sourced clues in a “Guess the
Civilization” format, revealing the answer at the end. Its starter catalog
includes historical societies and living cultures; it is not exhaustive.
Filter topics with `--story-category historical`, `living_cultures`, or a
regional category.

```bash
python -m cli.generate civilizations_through_time --format short --visual-mode images \
  --short-duration 60 --allow-paid-images --max-images 12 --motion
```

Video and hybrid modes are also supported with their respective paid-consent
flags and limits. Text and image generation can both incur charges. The guessing
format is prompt-guided, not automatically verified: review the title,
narration and visuals for premature reveals and historical accuracy before
publishing. Source attribution in the video description can reveal the answer.
The scheduler example is disabled and requires review before publication.

#### Continuous time-lapse prototype

City, Port and Civilization Time Machine support an opt-in continuous video
Short. This mode uses AI-generated video only; it does not fetch external
images. For example, use the included licensed music:

```bash
python -m cli.generate port_time_machine --format short --short-duration 60 \
  --visual-mode video --continuous-video --time-lapse --allow-paid-video \
  --max-video-clips 12 --audio-mode music --music-file assets/music/morning-kevin-macleod.mp3
```

Replace `port_time_machine` with `city_time_machine` or
`civilizations_through_time` to use those catalogs.
Use `--audio-mode narration` without `--music-file` for speech, or
`--audio-mode narration-music --music-file PATH` for both. Music loops if
needed, with fades; the program cannot verify its license. Use `--audio-mode none`
without `--music-file` for a silent video. It contains a silent audio track for
upload compatibility. Music-only and silent output have no spoken narration or
narration subtitles. Time-lapse currently supports
Shorts of 30–60 seconds. Scheduled time-lapses require private review.
It requires `--continuous-video-max-slowdown 1.0` (the default) and no
`--motion` effect.

The included track is "Morning" by Kevin MacLeod, licensed under CC BY 4.0.
You must add the attribution in [assets/music/README.md](assets/music/README.md)
to the video description, including a note that the music was trimmed, faded
and mixed when applicable. Manual uploads do not add this credit; edit the
description before sharing. Scheduled music jobs add the configured
`music_credit`. Other tracks require their own licensing review.

The renderer extends short Gemini clips, using the last generated frame when
starting a new extension group. A generated sequence can still drift or have
visible seams, and the automatic visual-quality report cannot guarantee
continuity. Dates and the final answer are overlaid after generation. The
configured `timeline_question` appears below each year until the last scene
reveals the answer. At
least three distinct source-supported years are required; city timelines
must also end in 1900 CE or later. This checks only whether years appear in
the source, not whether the reconstructed scenes are accurate. Historical
ports and civilizations do not require a modern end date. A civilization
time-lapse depicts a single chosen location, not the whole civilization;
sources may lack enough explicit dates, in which case generation stops.

Video and text generation are billable. The request plan and estimated video
output cost are logged before video generation when pricing is available;
provider pricing, input charges and cumulative extension billing can differ.
Review the source, visual continuity, generated dates, answer and music rights
before publication. The source attribution in the description can reveal the
answer.

#### Port Time Machine

The `port_time_machine` niche presents a port's history as “Guess the Port,”
with clues leading to a final-scene reveal. The starter catalog is not
exhaustive. Filter with `--story-category river_ports`, `sea_ports`,
`ocean_ports`, `historical_ports`, `medieval_ports`, `ruined_ports`, `india`,
or a regional category. `ruined_ports` identifies archaeological sites, which
may be in or near places that are still inhabited. Categories
can overlap for ports on navigable rivers that also serve seagoing vessels;
sea and ocean categories are practical geographic groupings, not strict
maritime boundaries.

```bash
python -m cli.generate port_time_machine --format short --visual-mode images \
  --short-duration 60 --allow-paid-images --max-images 12 --motion
```

Video and hybrid modes are also supported with their respective paid-consent
flags and limits. Text and image generation can both incur charges. This is a
standard story, not the fixed-viewpoint, dated City Time Machine renderer.
The chronological clues and final reveal are prompt-guided, not automatically
verified; review them and the historical reconstructions before publication.
Descriptions include source attribution that may reveal the answer. The
scheduler example is disabled and requires review before publication.

#### Add a niche without Python changes

All existing niches have manifests in [`config/builtin_niches/`](config/builtin_niches/).
Their large topic catalogs remain in [`config/niches/`](config/niches/) and are
referenced by `catalog_ref`; shared catalog fragments remain in their current files.
The manifest is the source for voice and publishing metadata.
Existing `YOUTUBE_<NICHE>_CHANNEL_ID` settings continue to take precedence
over `YOUTUBE_CHANNEL_IDS`, a JSON mapping of niche IDs to channel IDs, which
in turn takes precedence over a manifest's `channel_id`. The mapping works
for custom niches too, for example in `.env`:

```dotenv
YOUTUBE_CHANNEL_IDS='{"architecture":"UCexample"}'
```

Channel keywords, descriptions, hashtags and categories are configured in each
niche manifest, rather than in separate metadata files.
Story manifests can select the reusable `standard`, `nature`, `nostalgia`,
`city_history`, `city_timeline`, or `food_history` behavior. These behaviors
retain their existing research and content safeguards; city timelines remain
Shorts, with TTS narration outside time-lapse mode.

For an eligible story niche, `time_lapse: true` enables the continuous
time-lapse option. Set `timeline_question` in its manifest to configure the
question shown below each year; omit it to show only dates and the final answer.
It must be printable, nonblank and trimmed, with at most 100 characters.
Changing it during a new run prevents resuming that run with different text.
The question setting alone does not enable time-lapse mode.

Copy [`config/custom_niches/example.yaml.example`](config/custom_niches/example.yaml.example)
to a new `.yaml` file in the same directory. The lowercase filename becomes the
niche ID. Set its voice, optional YouTube channel ID, category, description,
keywords, hashtags, persona and topics in that file. Restart the CLI or runner
after adding or editing a configuration. Topics are researched from Wikipedia
and use the existing storytelling pipeline, including all three visual modes:

```bash
python -m cli.generate architecture --format short --visual-mode images --allow-paid-images --max-images 12
python -m cli.generate architecture --format short --visual-mode video --allow-paid-video
python -m cli.generate architecture --format short --visual-mode hybrid --allow-paid-images --allow-paid-video
```

Only copy the example to `architecture.yaml` if you want to enable it. Custom
IDs must not collide with built-in niches. You may instead set
`YT_STUDIO_NICHES_DIR` to another directory; it must exist before startup.
The default `story` adapter uses Wikipedia. For a data niche, set `adapter` to
`fred`, `sec` or `space` and provide the corresponding catalog in the same file.
See [`fred_example.yaml.example`](config/custom_niches/fred_example.yaml.example)
and the existing catalogs under [`config/niches/`](config/niches/) for the
adapter-specific fields. These adapters retain their existing sources,
credentials and limitations; new data sources or fundamentally new visual
strategies still require code. Paid consent, request limits, resume checks and
publication review still apply.

```bash
python -m cli.generate world_history --format short --visual-mode images \
  --short-duration 60 --allow-paid-images --max-images 12 --motion
python -m cli.generate world_history --format all --visual-mode hybrid \
  --short-duration 60 --long-duration 180 --allow-paid-images --allow-paid-video \
  --max-images 40 --max-video-clips 40 --motion
python -m cli.generate world_history --format long --visual-mode video \
  --long-duration 180 --allow-paid-video --max-video-clips 40
```

This uses Gemini Nano Banana 2 (`GEMINI_SCENE_IMAGE_MODEL`, default
`gemini-3.1-flash-image`) for image-based modes and Edge TTS. `video` remains
the default. New `images` runs generate enough stills to keep each shot at
most ten seconds; `all` also needs a separate vertical highlight sequence.
Each generated still counts toward `--max-images`. `hybrid` uses a still per scene as a Gemini
image-to-video reference. New hybrid plans start a full-length video clip before
the three-second mark of each output and aim for approximately 20% moving video. The
actual percentage may be higher or lower. The planner can reduce the configured
`GEMINI_VIDEO_DURATION_SECONDS` to fit the opening scene, down to three seconds,
and uses that length for the run's video requests. If no eligible opening scene
can fit a full three-second clip, the run stops before paid image or video requests.
It also stops if the separate Short highlight is too short. Allocations are
mechanical, not ranked by emotional importance. `--motion` adds a gentle zoom.
Image and hybrid modes are available for storytelling niches, including
`science_space --space-stories`; they cannot be combined with native audio,
continuous video, storyboards, or the compatibility flag `--ai-video`. Hybrid
requires the Gemini video provider and consent for both image and video calls.
Image and hybrid CLI runs burn captions by default; pass `--no-burn-captions`
to keep only the sidecar SRT. New image-based runs use Edge TTS sentence
boundaries for caption timing, with approximate timing within each sentence.
Rendered audio/video timelines are checked for missing video coverage and large
frame-timestamp gaps, including after captions are burned.
Vertical burned captions are raised to leave room for interface controls; preview
them in YouTube Shorts, since overlays vary by device. Scheduled jobs use their
explicit `burn_captions` setting instead.
Image prompts request a single culturally and historically grounded view without
writing-bearing objects, but the model may still generate misleading text or
artifacts. Review every image, historical claim and pronunciation before publishing.
Prompt changes apply to new runs; existing image or hybrid plans with an older
template cannot be resumed with a different template.

Images incur provider charges. `--max-images` bounds the total planned requests,
but is not a dollar budget, and image charges are **not** included in the video
budget ledger. `--max-video-clips` separately caps hybrid video requests. The
video budget ledger applies to hybrid video requests; providers may bill the
full requested clip length and input. Older saved hybrid plans retain their original allocations when resumed and may
not start with video. Check provider pricing: a 20% video
runtime does **not** guarantee a 20% video-generation cost. Planned request
counts and maximum requested video seconds are logged before image generation.
Plans, prompt templates, models, narration hashes, asset hashes, and retained
request/pending markers are saved in the run directory. Missing previously
requested assets are not regenerated automatically. Resume with the same
mode, format, duration targets, models, prompts, and consent; inspect the media
and provider billing before removing an unresolved pending marker.
For image/hybrid and duration-targeted runs, saved source, script, narration,
and timing fingerprints must also match; older runs without the required
provenance cannot be resumed automatically.
Previously saved image and hybrid plans may reject changed image templates
rather than reusing or automatically regenerating paid assets. Legacy image
runs keep their original one-image-per-scene plan when resumed.

Duration flags apply only to storytelling with TTS. A Short target is 1–60 seconds;
a long target is at least 120 seconds, with no fixed application-level maximum.
Use the relevant flag for `short` or `long`, or both for `all`. The script prompt
estimates a word range of 116–127 words per minute for Shorts and about 135
words per minute for long-form stories, including the final invitation. Actual
speech rates vary by voice and text. TTS is measured **before paid visuals**: a Short must be at least
90% of its target and fit within it with a frame margin; a long video must be
within 90–110% of its target. For `--format short`, narration outside this range
is adjusted to 0.90x–1.15x speed if that fits, and the adjusted audio is measured
before requesting visuals. The fitter aims for the middle of the range when
possible, but accepts a measured fit near either edge. The adjustment is logged.
For a new Gemini-written Short, if measured narration cannot fit, the pipeline
uses the measured speech rate to request up to two revised scripts and synthesizes
and checks each before requesting paid visuals. This also applies to Shorts
without an explicit duration target. Word counts guide generation but do not
reject these Shorts before their audio is measured. Extra text generation may be billable.
If the narration still cannot fit, or another duration check fails, the pipeline
stops rather than padding claims or truncating speech. Existing saved runs are
not rewritten automatically; start a new run with an appropriate source,
target, or voice.
Actual provider output limits, available source material, and request caps can
limit feasible durations. In `all`, the final scene remains the standalone
Short and starts with the same question as the long video.

For scheduled stories, use `duration_seconds` per job because each job has one
format. Choose `visual_mode: images` or `hybrid`, set `allow_paid_images: true`
and a reviewed `max_images`; hybrid also needs `allow_paid_video: true` and a
reviewed `max_video_clips`. `motion: true` adds zoom. Omitting these settings
preserves the prior video-mode and duration behavior.

### Other command-line options

Every command also accepts `-h` or `--help`; subcommands accept it after the
subcommand name. `python -m cli.youtube` global options precede the subcommand.

| Command | Options and arguments |
| --- | --- |
| `python -m cli.schedule` | `--config` (required schedule file), `--dry-run`, `--status`, `--days`, `--approve-job`, `--approve-date`, `--confirm-approval`, `--resolve-job`, `--resolve-date`, `--confirm-skip`. |
| `python -m cli.runner` | `--config` (required schedule file). |
| `python -m cli.cleanup` | `--config`, `--retention-days`, `--apply` (otherwise preview only). |
| `python -m cli.notifier` | `--test-email` (send one test instead of running the worker). |
| `python -m niches.refresh_story_catalogs` | `--niche` (required catalog). |
| `python -m cli.storyboard draft` | `--niche`, `--output` (required), `--category`, `--space-stories`, `--allow-paid-text`. |
| `python -m cli.storyboard plan` | `--script`, `--characters`, `--niche`, `--output` (all required). |
| `python -m cli.storyboard render` | `--output`, `--max-video-clips` (required), `--allow-paid-video`, `--max-character-images`, `--allow-paid-character-images`. |
| `python -m cli.youtube` global | `--niche`, `--log-level`; select a subcommand below. |
| `python -m cli.youtube trending` | `--limit`, `--page-token`, `--region`, `--category`. |
| `python -m cli.youtube search` | `query`, `--limit`, `--page-token`, `--region`, `--published-after`, `--order`, `--duration`. |
| `python -m cli.youtube upload` | `--file` (required), `--from-run`, `--thumbnail` or `--generate-thumbnail`, `--captions`, `--publish-captions`, `--processing-timeout`, and the metadata options below. |
| `python -m cli.youtube list` | `--page-size`, `--page-token`. |
| `python -m cli.youtube get` | `video_id`. |
| `python -m cli.youtube update` | `video_id`, `--cancel-schedule`, `--clear-tags`, and the metadata options below. |
| `python -m cli.youtube thumbnail` | `video_id`, `--file` or `--generate-thumbnail` (one required), `--from-run`, `--video`, `--processing-timeout`. |
| `python -m cli.youtube banner` | `--file` (required). |
| `python -m cli.youtube channel` | `--description` or `--use-description`, `--apply-keywords`. |
| `python -m cli.youtube hashtags` | `video_id`, `--audio-language`. |
| `python -m cli.youtube captions` | `video_id`, `--file` (required), `--language`, `--name`, `--publish`. |
| `python -m cli.youtube delete` | `video_id`, `--confirm VIDEO_ID` (required; permanently deletes). |

YouTube upload/update metadata options are `--title`, `--description`, repeated
`--tag`, `--category`, `--language`, `--audio-language`, `--privacy`,
`--made-for-kids` / `--no-made-for-kids`, `--synthetic-media` /
`--no-synthetic-media`, and `--publish-at` or `--next-morning`. Update can use
`--clear-tags` instead of `--tag`. See [YouTube publishing](#youtube-publishing)
and [automatic scheduling](#automatic-video-scheduling) for permissions and
safety details.

For new renders, optionally enable gentle video zoom and burned-in subtitles:

```bash
python -m cli.generate economics --format short --motion --burn-captions --allow-paid-video
```

Both options are off by default. `VIDEO_MOTION=true` and `BURN_CAPTIONS=true`
also enable them in `.env`. Caption burning requires FFmpeg's `subtitles`
filter (libass), and adds an encoding pass. The subtitles are estimated from
scene duration, not word-aligned, so review their timing before publishing.
Zoom can crop video edges slightly. These options also work with `--resume`;
resume reuses saved clips and narration where available.

Progress is logged to the terminal at INFO level by default. Use
`python -m cli.generate economics --allow-paid-video --log-level WARNING` for less output.

The pipeline writes a timestamped directory under `output/<niche>/` containing
the dataset summary, script blueprint, generated scene clips and audio,
`final_longform.mp4`, `final_short.mp4`, and `subtitles.srt` as applicable.
For `all`, `short_subtitles.srt` contains the highlight subtitles. Subtitles
are approximate and are not burned into the video unless requested.
The script can specify chart date windows and multi-panel comparisons for
individual scenes; panels retain separate units and require the series to be
present in the selected dataset. Scene windows are not inferred from narration,
so review the script and visuals for consistency. An existing run's saved
charts do not gain these new views when resumed.

If assembly fails after narration and clips have been saved, reuse them
without another video or TTS request:

```bash
python -m cli.generate economics --format all --allow-paid-video --resume path/to/interrupted/run
```

Use the original niche and format. The command rechecks source freshness and
rotation history, then writes outputs in the same directory; existing assembly
outputs there may be overwritten. Older chart-only and mixed-image runs cannot
be resumed by the video-only pipeline; inspect their saved media and billing.

## Topic rotation and freshness

The three data-driven niches are:

- `economics`: U.S. macroeconomic, housing, financial and sector data via FRED.
- `tech_sec`: SEC financial data and comparisons for technology companies;
  this is not yet a general software/product case-study research tool.
- `science_space`: NASA Exoplanet Archive counts grouped by discovery year and
  method. Counts describe planets currently in the archive, not what was known
  at the end of each year. The incomplete current year is excluded. It also
  includes NOAA Space Weather Prediction Center monthly mean sunspot numbers;
  the incomplete current month is excluded. Sunspot numbers describe observed
  solar activity, not predictions or direct effects on Earth. NASA JPL CNEOS
  provides annual counts of reported fireballs, excluding the current year.
  These are selected US Government sensor reports, not a census of all
  fireballs; reporting is delayed, values can be revised, and CNEOS does not
  independently verify the events.

### Broader space storytelling

The optional `science_space` storytelling mode draws from the NASA Science
sources listed in `config/niches/space_stories.yaml`. The catalog covers the
universe, galaxies, black holes, stars, astrobiology, exoplanets, planets,
moons, small bodies, telescopes, and missions. It is a starter catalog, **not an
exhaustive account of space**. The data topics remain in
`config/niches/science_space.yaml` and the existing chart pipeline.

```bash
python -m cli.generate science_space --space-stories --format short --allow-paid-video --max-video-clips 6
python -m cli.generate science_space --space-stories --story-category black_holes --format short --allow-paid-video --max-video-clips 6
```

Stories use paid AI video; `--allow-paid-video` is required. The optional
category can be `cosmology`, `galaxies`, `black_holes`, `stars`, `astrobiology`,
`exoplanets`, `solar_system`, `planets`, `moons`, `dwarf_planets`,
`small_bodies`, `missions`, or `telescopes`. Selection is random among unused
topics; a category can be exhausted until the global story rotation completes.
Space stories use separate story history from the data pipeline. Resume using
the same `--space-stories`, category, format, and other original options.
Long-form stories use source-based duration rather than a fixed 8–10 minutes.

Each story fetches its configured NASA page, saves the bounded research and URL
with the run, and includes NASA attribution in generated upload descriptions.
Source pages may change or become unavailable; failures stop generation rather
than fabricate research. Review scientific accuracy, outdated mission status,
captions, and media rights before publication. AI visuals are illustrative
reconstructions, not actual telescope imagery or mission footage.

### Data topic rotation

Each run selects a topic before requesting a script. The economics catalog
covers U.S. housing, healthcare spending and prices, education and childcare,
energy, agriculture, employment across industries, business lending, trade,
GDP and financial conditions using curated FRED series and comparisons.
Quarterly healthcare spending, GDP, exports and imports are seasonally adjusted
annual rates, not quarterly totals. The quarterly market value of nonfinancial
corporate equity liabilities is a financial-accounts measure, **not** a stock
index or investment return; no S&P 500 series is included. This is a selection
of indicators, not coverage of every industry.

Each dataset links to its FRED series and underlying source. Check the
[FRED terms](https://fred.stlouisfed.org/legal/) and individual series'
rights, attribution and permitted uses before generation or publication,
including commercial and AI-related use; source rights can change.
The SEC catalog covers over 80 tickers, with revenue, income, R&D, cash and
debt, gross profit, operating income, cash flow and profitability margins. It
includes quarterly and annual topics and selected company comparisons. Free
cash flow is calculated as operating cash flow minus purchases of property and
equipment; it is a non-GAAP measure and other definitions can differ. Gross
and operating margins divide the corresponding profit or income by revenue.
Derived metrics require the underlying facts for the same reporting period,
and margins require positive revenue. Multi-series flow topics, including
company comparisons, use only observations with identical period start and end
dates; companies with different fiscal calendars may have no eligible
comparisons. The latest available facts may come from different filings.
Tickers are resolved through the SEC's company directory; topics without
required facts or sufficient matching history are skipped. These company-wide
facts do not themselves provide product breakdowns or stock prices.

The selector expands these curated topics into 1-, 5-, 10-, and 20-year
economic histories and 1-, 5-, and 10-year SEC histories, where enough data
exists. It ranks eligible topics by the strongest component's latest change
against up to 60 previous changes for that same series, using an empirical
percentile rather than comparing raw changes across unrelated measures. Weekly
data uses week-over-week changes; monthly, quarterly, and annual data use
year-over-year changes. Rates use percentage points, while other measures use
percent changes only with a sufficiently positive baseline. A zero change
scores zero. Candidates without a score rank after scored candidates; ties and
unscored candidates use rotation order. When there are enough observations, the
prompt receives high/low evidence over the preceding year. Monthly highs and
lows are described as 12-month results among monthly observations, not weekly
measurements. These signals are not predictions or evidence of causation.

After a successful render, the selected topic, source fingerprints, title, and
visual style are recorded in `state/<niche>_history.json`. Set `STATE_DIR` to
choose a different directory; keep it persistent across runs. The default
directory is ignored by Git. The history is locked during a run on Linux/macOS,
so simultaneous runs for the same niche wait for each other. Failed runs do
not record a selection.

Each exact combination of datasets, companies, angle, and timeframe has a
120-day cooldown, separately for each niche. Older history entries without a
combination key block every timeframe of their original topic for 120 days.
Independently of the cooldown, every previously used dataset must have a newer
or revised latest observation, and each previously used SEC company must have a
newer filing. Observations must not be in the future or older than 35 days for
weekly, 120 for monthly, 210 for quarterly, or 550 for annual data. The selector skips
stale, unchanged, unavailable, or insufficient histories and reports an error
if none qualify. Comparing only the latest
observation is conservative and may miss revisions to older data. The last
five recorded titles are included in the script prompt, and chart styles and
palettes rotate between successful runs. Data scripts use a repeatable
question, evidence, and answer structure, with a different
audience-focused lens for economics, tech filings, and science. Titles and
viewer relevance must remain grounded in the supplied data; prompts cannot
guarantee accuracy, subscriber conversion, or future audience growth.

For new Gemini-generated scripts across all niches, the first spoken sentence
is a question, and the final scene ends with an answer followed by a short,
niche-relevant like-and-subscribe invitation. With `--format all`, the final
scene is also the standalone Short: it repeats the opening question, answers it,
and shares the single invitation at the end of both videos. Data Short rewrites
retain the question and invitation. Existing script length and audio duration
limits still apply. Resumed runs retain their saved scripts and invitations.
The checks cannot verify that an answer is factually correct or answers the
question; review every script before publication. Native-audio generation can
also differ from the script, so review the spoken audio in every clip.

These are local-render records, not YouTube upload history: videos uploaded
manually, videos made before tracking, and completed renders interrupted before
the history write are not tracked. Prompt guidance cannot guarantee unique
scripts, monetization, or publishing frequency. There is no automatic override
when the queue is exhausted.

Each selection scans eligible curated sources and can download many large SEC
Company Facts files; it may be slow and data-intensive. SEC requests are
throttled and the raw-facts cache is bounded. There is no autonomous scheduler,
daily filing trigger, dynamic FRED search, or state/metro ranking; the scan
runs when generation is invoked.

The data pipeline uses Matplotlib charts, Edge TTS, approximate subtitles,
and optional YouTube uploading. The CLI provides manual YouTube metadata trend
lookup, but does not yet feed trends into topic selection or schedule research.
For FRED quarterly series, generated narration must use quarter wording rather
than treating the period-start date as a monthly reading. Percentile claims must
match the recorded absolute-change percentile and identify it as a magnitude.
For invalid wording, Gemini requests one revised script before any visual
requests; this may incur an additional text-generation charge. After a
percentile wording failure, the retry omits the percentile from the prompt and
asks the model not to mention it. The original data remains available for
charts. If the revision also fails validation, generation stops and identifies
the field that failed. Stat-card scenes with multiple
observations use a trend chart, and subtitle chunks are balanced for readability.
Caption timing remains approximate and requires review.
The data pipeline does not include Manim, word-level alignment,
automatic music, or chapters. The scheduler can optionally create a thumbnail
from a video frame and the video title. Review facts, rights, and the final video
before publishing. No niche, RPM, reach, or monetization outcome is guaranteed.

Without configured storytelling duration targets, standard long-form scripts target 25–30 scenes and 1,350–1,500 spoken words; their
measured rendered duration must be 8–10 minutes. Narration over 590 seconds is
sped up to target about 590 seconds, by at most 1.15x, without cutting speech.
If it is shorter than 480 seconds or reaching the target requires a larger
speed-up, the run stops.
Data Short scripts target 5–6 scenes and 90–120 written words, aiming for
45–55 seconds. Word counts do not account for numbers spoken aloud. If measured
audio exceeds the speed-adjustment limit, TTS data Shorts using Gemini scripts
and the FFmpeg assembler are rewritten and resynthesized up to twice before visual
generation; this can incur extra API usage. Each rewrite is saved separately.
An unresolved scheduler slot still requires manual inspection and recovery.
Short-only measured audio
must be at least 45 seconds. At 57 seconds or longer, narration is sped up to
target 55 seconds, by at most 1.25x; longer narration requiring a greater
speed-up is rejected. The complete rendered video must be at least 45 and
under 58 seconds, or the run stops with an error. In `all` mode the highlight
narration is time-adjusted to fit 45 seconds without cutting it off; large
adjustments may affect how natural it sounds. Actual narration durations
depend on the voice and speaking pace.

### AI video and data charts

Video mode uses the provider-neutral video generator for scene visuals across niches.
Generation requires explicit paid consent; numerical source data and narration
remain separate from the illustrative clips.
Generated footage is not evidence and may contain misleading details or text
despite the prompt, so review it before publishing.
New AI-video prompts request photorealistic reconstructions across data and story
niches, but realism and factual accuracy are not guaranteed. Saved data prompts
for TTS runs remain in use on resume; older story runs retain their original
visual directions rather than mixing styles. Story runs stop if saved prompts
no longer match the template; older native-video plans may also refuse to resume
after a prompt change.

For `economics`, `tech_sec`, and `science_space`, still images can replace paid video:

```bash
python -m cli.generate economics --format short --visual-mode images \
  --allow-paid-images --max-images 12 --motion
```

This requests one paid scene image per script scene, plus a separate vertical
highlight image for `--format all`. It generates no AI video. Image requests
are not covered by the video budget; text generation can also incur charges.
Selected data scenes receive a locally rendered chart for the first 60% of the
scene; scenes without a selected metric show the illustration alone. Add
`--chart-mode timed-overlay` to select sentence-level chart timing instead,
which requires an additional text-model request. `ai-generated` chart mode,
native audio, and continuous video cannot be combined with data image mode.
Review chart accuracy, timing, captions and illustrative images.
Resume with the same niche, format, visual and chart modes and paid-image consent:

```bash
python -m cli.generate economics --format short --visual-mode images \
  --allow-paid-images --max-images 12 --motion --resume path/to/interrupted/run
```

Saved images and their plans are verified and reused; image model or prompt
changes prevent reuse. The image limit is a request-count cap, not a spending
cap. Scheduled data jobs can also use image mode with paid-image consent.

Hybrid mode uses both paid images and paid video, with locally rendered compact
charts over selected metric scenes. The chart leaves the opening footage visible.
For example:

```bash
python -m cli.generate science_space --format short --visual-mode hybrid \
  --allow-paid-images --allow-paid-video --max-images 12 --max-video-clips 6 --motion
```

`--chart-mode timed-overlay` also works with data hybrid mode. `ai-generated`
charts, native audio, and continuous video require a different visual mode.

```bash
python -m cli.generate economics --format short --allow-paid-video --max-video-clips 6
python -m cli.generate tech_sec --format short --allow-paid-video --max-video-clips 6
python -m cli.generate science_space --format short --allow-paid-video --max-video-clips 6
```

All three data niches support two optional chart treatments:

```bash
python -m cli.generate economics --format short --chart-mode ai-generated --allow-paid-video --max-video-clips 6
python -m cli.generate economics --format short --chart-mode timed-overlay --allow-paid-video --max-video-clips 6
```

Replace `economics` with `tech_sec` or `science_space` as needed. Without
`--chart-mode`, video mode has no charts; image and hybrid modes use local charts.
Chart style is selected once per successful run: line, bar comparison,
dual-axis (with multiple series), or a stat card (for a single observation).
Comparison scenes render separate line panels, and a stat-card style with
multiple observations renders a line. Pie charts are not implemented; most
configured economic time series are not parts of a common whole.

- `ai-generated` sends selected dated observations, units, labels, and source
  to the video model and asks it to draw a chart within the footage. For long
  series, at most 80 evenly sampled observations per series are sent. The model
  can distort values, labels, or trends; **do not treat its chart as evidence**.
- `timed-overlay` uses Edge TTS sentence timestamps and a text-model-selected
  sentence range and top/center/bottom position to overlay a compact data-backed
  chart with a translucent dark background on the footage. Chart lines and labels
  remain opaque for readability. It shows a trend for multiple observations, a
  value for one, and separate panels for series comparisons. When the narration explicitly
  quotes a matching full-series average, the chart labels that average and its
  date range. Matching narrated quarterly and annual changes or anomaly
  percentiles may also appear as sourced callouts. Timing is sentence-level,
  not word-level; chart selection, timing, position and mobile readability still
  need human review. The visual model is asked to leave room, but may not do so.

Both chart treatments affect only scenes selecting a metric or comparison; other
scenes use illustrative visuals throughout. They fail before paid visual requests if no metric
is selected. With `--format all`, the highlight gets a chart only if its scene
selects one. AI modes require TTS and FFmpeg and cannot use `--native-audio` or
`--continuous-video`. Timed overlays save sentence selections in
`chart_cues.json`, tied to the saved script, narration audio and TTS timings;
changes to these inputs are rejected on resume. Text-model and TTS services are also used before video
generation and text requests may incur charges.

For scheduled data jobs, select `visual_mode` and the required paid consents;
`chart_mode` is optional. Scheduled jobs publish without a manual review step: test and
review manually before enabling them. Resume with the same mode, niche, format
and AI-video settings; saved clips and timing selections are reused.
The disabled economics and SEC examples select `timed-overlay` with paid
opt-in already set. Enabling them starts billable generation and automatic
publication. For video only, remove `chart_mode` or set it to `null`.

Older chart-only and full-screen split modes are no longer supported. Remove
their settings from schedule configurations or select `timed-overlay`; existing
runs using them cannot resume in the new pipeline.

Video requests are billable, subject to model availability, and require
`--allow-paid-video`. The clip limit is not a monetary budget. The default
provider is Gemini; configure `VIDEO_PROVIDER`, `GEMINI_VIDEO_MODEL`, and
`GEMINI_VIDEO_DURATION_SECONDS` as described below. Script generation still
uses the configured Gemini text model independently of the video provider. Gemini
video requests use the preview Interactions API with API version `v1beta`.
By default, FFmpeg slows clips that are shorter than the Edge TTS narration
instead of replaying them, and discards generated clip audio. Long narration
can therefore make the footage noticeably slow without adding video requests.

To resume, pass the same niche, format, and provider settings
alongside `--allow-paid-video` and `--resume OUTPUT_DIR`. Saved clips are reused;
missing clips may incur new charges. A lost provider response may have been
billed even if no clip was saved. A pending marker blocks an automatic retry;
inspect the saved media and provider history before removing it. Source freshness and history are rechecked
before resuming. For manual YouTube uploads, review whether synthetic-media
disclosure is required and use the `python -m cli.youtube` disclosure option.

### Estimated video spending control

The budget is **off by default**. To enable it, set all three variables in the
private environment file used by the process (for Docker, `secrets/runtime.env`):

```dotenv
VIDEO_MONTHLY_BUDGET_USD=20
VIDEO_PRICE_PER_SECOND_USD=0.069504
VIDEO_BUDGET_MODEL=gemini-omni-1.2-flash
```

The rate is an example, not a pricing guarantee: check current provider pricing,
output resolution and model before setting it. The model must match
`GEMINI_VIDEO_MODEL`. Before each request the app atomically reserves its
estimated output cost in `STATE_DIR/video_budget.sqlite3`, shared by processes
using that same persistent state directory. Continuous extensions reserve the
full expected cumulative output duration for each request. Reservations persist
even after errors or ambiguous responses, and the limit resets on the UTC
calendar month. `python -m cli.schedule --status` shows the current month's reserved
estimate, not the actual bill. Back up this ledger and do not delete or edit it
to bypass a limit; inspect provider billing and uncertain operations first.

This is **not a provider billing cap**: it cannot account for input/text charges,
taxes, provider retries, pricing changes, actual billing rules, requests from
other applications or processes using a different state directory, or charges
after a ledger reset. Set provider-side budgets/alerts as well and monitor
actual billing. The existing clip limit and paid consent still apply.

### AI-video storyboards

The optional long-form storyboard workflow creates Edge TTS narration and one
AI-video shot per sentence. For each character assigned to a shot, it generates
one reusable Nano Banana reference image and supplies it to the relevant video
requests. It does not use still images as scene footage. Character sheets
contain descriptions, not external image paths. Visual identity and historical
accuracy are not guaranteed; review the images and video.

```bash
python -m cli.storyboard draft --niche world_history --allow-paid-text \
  --output output/story_draft
# characters.json example: {"characters":[{"id":"person","description":"An adult in a blue coat."}]}
python -m cli.storyboard plan --script output/story_draft/script_blueprint.json \
  --characters characters.json --niche world_history --output output/storyboard_review
python -m cli.storyboard render --output output/storyboard_review \
  --allow-paid-video --max-video-clips 150 \
  --allow-paid-character-images --max-character-images 2
```

For scenes without recurring people, use `{"characters":[]}`. Review and edit
shot prompts and assign character IDs in `storyboard.json`, but do not change
the narration, timing, or audio. A character is only referenced when assigned
to a shot. References require Gemini Omni 1.2 Flash for video; the image model
defaults to `gemini-3.1-flash-image` and can be set with
`GEMINI_CHARACTER_IMAGE_MODEL`. One billable image request is made per used
character and one video request per shot. Both explicit permissions and limits
are required when characters are used; if no characters are assigned, image
permission is unnecessary. Short clips are slowed to cover narration. Limits are
request counts, not spending caps. The video budget does not cover image
charges. Check provider pricing and review before publication.

For an automated long-form storytelling schedule, set `motion: false`,
`allow_paid_video: true`, and a `max_video_clips` large enough for every
sentence. Explicitly authorize character images in the job:

```yaml
storyboard:
  allow_paid_character_images: true
  max_character_images: 2
```

Automatic storyboards identify up to two recurring people; no reference is
generated when none are identified. Scheduled jobs publish without human review
and can incur substantial charges. For science storytelling, also set
`space_stories: true`. Food-history scripts and prompts remain subject to the
cattle-meat exclusion.

Existing image-based storyboard plans and removed Short visual-mode settings
cannot be resumed or loaded. Create a new video-only plan and remove
`visual_mode`, and obsolete image-permission and image-limit fields from old schedules.
Existing `storyboard: {}` jobs must be updated with the new image opt-in and
limit before they can be enabled. Existing schedules with removed options fail
validation until migrated; do not enable paid generation without reviewing the
new costs and explicitly opting in. Partially rendered text-only storyboards
cannot resume under the new reference protocol; inspect their paid requests and
start a new output directory.
Inspect any pending paid requests and provider billing before retrying; changed
plans and incomplete requests fail closed. Schedule slot hashes change for
this migration, so reconcile existing incomplete slots rather than rerunning
them blindly.

### Continuous AI video with TTS

For Shorts and longer videos, `--continuous-video` uses the same Edge TTS voice across
scenes and fits generated footage to each scene's narration:

```bash
python -m cli.generate economics --format long --continuous-video --allow-paid-video --max-video-clips 80
python -m cli.generate world_birds --format long --continuous-video --allow-paid-video --max-video-clips 80
```

The mode uses Gemini's Interactions API and requires
`GEMINI_VIDEO_DURATION_SECONDS` between 3 and 10. It extends each sequence
up to 30 seconds, then starts another using the last frame as a visual reference.
Before video generation, a separate Gemini text request creates
`continuity_sheet.json` from the script. It records a shared visual style,
recurring subjects and scene-specific action, setting, lighting, camera and
whether to continue from or reset the previous scene's reference. Continuations
within a scene still use the previous sequence's frame. Scene-level reference
resets prevent unnecessary carryover, but the model can still produce incorrect
or inconsistent imagery. Review the saved sheet and footage; the sheet is not
a factual verification or a guarantee of reference adherence. This text request
can incur charges and is not included in the video budget estimate.

Sentence timings provide narration context for each generation turn. When a
scene requires multiple sequences, the assembler moves a sequence crossfade
toward a nearby sentence start or end (within 0.75 seconds when possible),
rounded to a video frame. If no suitable boundary is nearby it retains the
original cut. Audio is not split or moved. Footage may hold its final frame
briefly after an earlier cut; exact semantic alignment is not guaranteed. Saved
continuity sheets are tied to the script and reused on resume. A
`continuity_sheet.pending` marker stops an automatic planning retry after an
ambiguous text request; inspect the run and provider history before removing it.
Earlier test runs without a sheet cannot be resumed in continuous mode.

Scene and sequence boundaries use short visual crossfades rather than fades to
black. The joins preserve the scene timeline; TTS audio is not crossfaded or
divided at video-request boundaries. Crossfades require an additional local
video encode. `continuous_video_max_slowdown` controls how much a clip may be
stretched to reduce extensions. The default, `1.0`, does not slow footage and may
require more requests and increase cost. Set a value of at least `1.0` separately
for each scheduled job, or for a manual run:

```bash
python -m cli.generate world_birds --format short --continuous-video --continuous-video-max-slowdown 1.5 --allow-paid-video
```

For example, `1.5` allows 10 seconds of footage to last up to 15 seconds; motion
may look less natural. The setting affects visuals, not narration speed. Plans
reserve a margin for clips returned slightly shorter than requested, so they may
still request another clip. If footage
still cannot cover narration within the configured limit, the assembler warns
and holds its last frame rather than exceeding the limit. New sequences use the
last visible source frame as their reference, including when narration is sped
up or the footage is slowed to fit.
Reference frames come from the video;
this mode does not request character images. Reference images and
extensions improve continuity but cannot guarantee the same subject, style,
motion or factual accuracy, and cannot eliminate flicker already present in
generated footage. Gemini clip audio is discarded.

After rendering, `visual_quality.json` records local FFmpeg checks for dark
intervals, frozen frames, possible brief brightness flashes and abrupt average
color changes. Color is sampled four times per second. These are review hints,
not a quality certification: intentional edits may be flagged, and artifacts
may be missed. Continuous videos receive the same mild contrast and saturation
grade across scenes; it is not automatic shot-to-shot color matching.
For continuous scheduled jobs, the report is bound to the final video's hash.
Missing or mismatched reports, dark intervals of at least two seconds, freezes
of at least three seconds, or three possible flashes within one second stop
the job in `validating` before upload. Legitimate shots can trigger the gate;
inspect the video and resolve the slot rather than blindly retrying.

For optional AI-assisted source and continuity review, set
`CONTINUITY_AI_QA=true` in the process environment or runtime environment file.
This sends the script and saved source to the configured `GEMINI_MODEL`, then
sends sampled frames and the applicable prior reference for each generated
turn. It can incur additional Gemini charges outside the video budget and
requires a multimodal-capable model. Failed or uncertain reviews stop before
the next video request; completed reviews are cached and ambiguous requests
leave pending markers. Inspect the saved report, media and provider history
before manual recovery. This review is off by default. It can miss errors or
flag correct material; it checks claims against the supplied source, not
whether that source is true. It cannot certify identity, factual accuracy,
motion continuity or cinematic quality.

The clip limit counts **every generation and extension request**, including
highlight clips for `--format all`. After narration is synthesized, the run
logs a rough 720p output-cost range based on the published rate of $0.069504 per
second; input tokens, retries, taxes, changes in pricing and actual provider
billing are not included. It is not a spending limit. Review
[current pricing](https://aistudio.google.com/docs/pricing#gemini-omni-1.2-flash)
before running. Interaction IDs, generated sequences and the plan are saved
locally for resume; the provider also stores interactions subject to its
retention policy. An interrupted or unrecorded response may still be billed.
Extensions can return the entire cumulative sequence, so fewer requests can
reduce generated output substantially; actual billing must be checked with Google.
Resume with the same request plan, slowdown setting and video frame rate.
Older test plans are not supported. Inspect saved media and billing before
changing settings or starting over.
The former `CONTINUOUS_VIDEO_MAX_SLOWDOWN` environment setting is no longer used;
move its value to each scheduled job or the manual command.

Resume with `--continuous-video`, the original format, model, duration and
`--allow-paid-video`. Missing narration
or interaction metadata after sequence generation must be inspected rather than
silently regenerated. A pending-request marker stops automatic retries after an
ambiguous or interrupted provider request; check billing and the saved media
before deciding whether to remove the marker and retry. The mode expects an
extension response to contain the complete extended sequence; unexpected lengths
stop the run for inspection.
`--continuous-video` cannot currently be combined with `--native-audio`.

To opt a scheduled job into the same mode, add `continuous_video: true` and
set `max_video_clips` high enough for all requests, including extensions. This
cannot be combined with `storyboard` or `chart_mode`. Jobs remain disabled
unless explicitly enabled, and scheduled uploads are published without manual
review. Enabling or disabling this mode changes the slot configuration hash;
inspect unfinished slots before changing it. Continuous runs reuse saved clips
when their request plan matches.

For example, configure Short and long-form storytelling jobs independently:

```yaml
- id: world_history_short
  # Other required job fields omitted
  format: short
  continuous_video: true
  continuous_video_max_slowdown: 1.0
  allow_paid_video: true
  max_video_clips: 12
- id: world_history_long
  # Other required job fields omitted
  format: long
  continuous_video: true
  continuous_video_max_slowdown: 1.5
  allow_paid_video: true
  max_video_clips: 30
```

Changing a job's slowdown limit changes its slot configuration hash; inspect
unfinished slots and paid requests before changing it.

Twelve is a request limit, not a guarantee that every Short will fit or a cost cap.

Captions in this mode use Edge TTS sentence timing metadata and spoken text;
long sentences are divided proportionally. Overlapping sentence intervals are
trimmed at the next sentence's start; timings too short to produce nonzero SRT
intervals fail explicitly. They are **not a transcription**, so review the
narration and captions before publishing. Existing subtitle files are not changed
until the video is assembled again. The existing independent clip and
native-audio modes are unchanged.

### Native audio for AI video

Use `--native-audio` to request spoken narration in Gemini-generated clips
instead of Edge TTS. All video requests remain billable:

```bash
python -m cli.generate economics --format short --native-audio --allow-paid-video --max-video-clips 6
python -m cli.generate mythology --format short --native-audio --allow-paid-video --max-video-clips 6
python -m cli.generate economics --format long --native-audio --allow-paid-video --max-video-clips 80
```

The script is split into sequential clip-sized passages (about 2.5 words per
configured clip second); a passage can span script scenes. Long videos typically
need many more clips than the default limit of 31. For `all`, separately generated
vertical highlight clips count against the same limit and may need a large
audio-and-video slowdown to fit 45 seconds. Native mode requires Gemini and
FFmpeg and does not support `--motion`. Timing and clip-count feasibility are
checked before video requests, but actual clip and final durations are checked
after generation and can still fail after charges.

Generated audio is **not verified** to contain the requested words: the model may
omit, change, repeat, or mispronounce narration, add sounds, or vary voices. An
audio track can exist without intelligible speech. Listen to every clip and
review all facts and approximate script-based captions before publishing;
captions are not a transcript. Invalid or missing audio streams stop the run;
inspect a saved bad clip before removing it to request regeneration. This mode
does not guarantee continuity between separately generated clips.

Resume with the same niche, format, `--native-audio`, provider/model/duration,
along with `--allow-paid-video` and
`--resume OUTPUT_DIR`. Saved clips and the clip plan are reused; missing or
retried clips may incur charges. Source freshness and history checks still apply.

## The Beautiful Days: nostalgia

The `nostalgia` storytelling niche explores everyday life in the 1950s through
1990s in the US, UK and Ireland, and continental Europe. Its
[`config/niches/nostalgia.yaml`](config/niches/nostalgia.yaml) catalog contains
80 subjects across ten themes. Five decades and three geographic groupings
produce **1,200 distinct candidate assignments**, not 1,200 verified stories.
Many combinations may be unsupported, geographically inappropriate, or lack
enough detail for a video.

Each run selects unused candidates using the locked story history, checks up to
20 Wikipedia introductions and at most three full articles, and requires a
decade and geographic term close together in the bounded source extract before
script generation. If no candidate passes, the run stops without generating
video; retry or select another category. This keyword check is only a
preliminary filter, **not proof** that a source supports a particular story.
Wikipedia can be incomplete or wrong, and generated scripts and visuals can
invent details. Review the source, script, narration, captions and synthetic
visuals before publishing; do not present reconstructions as archival footage.
Long-form length depends on available source material.

```bash
python -m cli.generate nostalgia --format short --allow-paid-video --max-video-clips 6
python -m cli.generate nostalgia --story-category food --format long --allow-paid-video
python -m cli.generate nostalgia --story-category decade_1970s --format short --allow-paid-video --max-video-clips 6
python -m cli.generate nostalgia --story-category region_uk_ireland --format short --allow-paid-video --max-video-clips 6
```

The ten subject categories are `childhood`, `food`, `shops`, `celebrations`,
`home`, `school`, `media`, `travel`, `crafts`, and `community`. Decade filters
run from `decade_1950s` through `decade_1990s`; region filters are `region_us`,
`region_uk_ireland`, and `region_continental_europe`. Select one category per
run. An exhausted category cannot repeat until the global topic cycle resets.
Unsupported candidates are not recorded, so they can prevent that cycle from
ever exhausting. Keep `STATE_DIR` persistent to preserve rotation.

By default, story videos use billable AI video generation and require `--allow-paid-video`;
script generation may also incur charges. The scheduler can optionally publish
nostalgia Shorts without manual review as described below. For an optional
private upload instead, configure `YOUTUBE_NOSTALGIA_CHANNEL_ID`, complete
YouTube OAuth, and add `--upload-private`; this does not schedule publication.

## Nature channels

Six storytelling niches cover nature worldwide:

| Niche | Topics |
| --- | ---: |
| `world_land_animals` | 135,263 |
| `world_aquatic_animals` | 27,464 |
| `world_trees` | 5,535 |
| `world_birds` | 12,140 |
| `world_flowers` | 39,380 |
| `world_insects` | 53 |

The insect catalog is a curated selection of unusual species, not a bulk
Wikidata import; add reviewed entries manually to preserve that focus. The other
catalogs combine curated entries with Wikidata species having English Wikipedia
articles. They are not exhaustive: land animals include many insects,
flowers cover selected plant families, and the current tree snapshot covers
selected genera and four regional Wikipedia categories. The tree refresh can
also add species from other regional categories. Taxonomic groups include
extinct species, and some genera include
shrubs. Habitat classifications are approximate, so aquatic, terrestrial, and
other channels can overlap. Wikidata and Wikipedia may contain errors or article
titles covering broader groups.

Each run selects one topic, fetches its English Wikipedia article, and prioritizes
available sections on appearance, habitat, life cycle, ecology and conservation
within a bounded extract. The script covers these subjects only where the
article supports them. New scripts prioritize source-supported unusual
structures, behaviors and adaptations as engaging hooks, explaining their
context without inventing traits or unsupported claims of uniqueness. If the
source lacks unusual details, the script uses supported defining characteristics.
This guidance applies to new scripts; resumed runs retain their saved scripts.
Some rare-species articles may be too short to meet the
minimum research requirement. Long-form length is source-based; sparse sources
may produce shorter videos. A new Short whose measured narration does not fit
can trigger up to two additional Gemini script requests, which may incur charges.
If the retries still do not fit, the run stops before requesting visuals;
try another topic or a shorter duration instead of padding unsupported facts.
Short-form timing rules still apply. Taxonomy and
conservation information can change.

```bash
python -m cli.generate world_land_animals --format short --allow-paid-video --max-video-clips 6
python -m cli.generate world_aquatic_animals --format short --allow-paid-video --max-video-clips 6
python -m cli.generate world_trees --format short --allow-paid-video --max-video-clips 6
python -m cli.generate world_birds --format short --allow-paid-video --max-video-clips 6
python -m cli.generate world_flowers --format short --allow-paid-video --max-video-clips 6
python -m cli.generate world_insects --format short --allow-paid-video --max-video-clips 6
```

For the curated insect catalog, optional `--story-category` filters include
`mantises`, `stick_leaf_insects`, `beetles`, `moths_butterflies`, `true_bugs`,
`aquatic_insects`, `ants_bees_wasps`, `flies`, `orthoptera`, and
`cockroaches_termites`. Categories share the niche-wide rotation history.

Video requests are billable. `--native-audio` is optional; otherwise Edge TTS
provides narration. The prompts request photorealistic documentary-style AI
video, **not real wildlife footage**. A model can depict the wrong species,
life stage, behavior, or habitat, and Wikipedia can be incomplete or outdated.
Review the article, script, visuals, narration, captions, and licensing before
publishing; do not present generated scenes as actual observations. Each run
saves its source URL and text, visual prompts, and clips. Resume with the same
niche, format, audio mode and provider settings; changing the saved visual
prompts is rejected to avoid mixing clips from different prompts.

## Storytelling channels

`food_history` explores dishes, ingredients, food traditions, and their
histories worldwide. Its catalog contains 1,825 curated and Wikidata-derived
research leads with English Wikipedia articles. The Wikidata expansion uses
selected dish, ingredient, and beverage classes or immediate dish subclasses,
with at least three Wikidata sitelinks. Candidate introductions were screened
for cattle-meat terms, not verified for historical accuracy, suitability,
source-text length, or distinct publishable stories; the catalog does not cover
every region. Categories
`africa`, `asia`, `middle_east`, `europe`, `americas`, `oceania`, and
`ingredients` are editorial filters, not claims of exclusive origin. Regional
tags for added topics use Wikidata country and country-of-origin claims and
may be incomplete, disputed, or missing. Review sources and generated visuals,
especially disputed origins and living traditions.
The niche excludes meat from cows, oxen, and calves, including beef and veal.
Milk, dairy products, and respectful depictions of living cattle are allowed.
A conservative term check rejects matching article titles or introductions and
generated scripts, including on resume, before generating video. Later research
sections may mention cattle meat as historical context, but generated scripts
must not. A matching source causes the run to fail for review. Term checks may
miss references or exclude unrelated uses, and negative visual prompts cannot
guarantee the generated video; manually review each script and video before
publication.

Food-history storytelling uses AI-generated video clips. Short clips are slowed to fit narration, and thumbnails are
locally rendered stills. AI scenes are reconstructions, not documentary footage.
Text research uses Wikipedia; generated video and text requests can incur
provider charges. The disabled example jobs need `allow_paid_video: true` and
`YOUTUBE_FOOD_HISTORY_CHANNEL_ID` configured and authorized before enabling.
The active schedule is not changed. For a manually generated Short:

```bash
python -m cli.generate --niche food_history --format short --allow-paid-video --max-video-clips 6
```

Optionally add `--story-category africa` (or another category above). The
catalog rotates independently, and an existing deployment must be
rebuilt/restarted to pick up the niche and catalog.

`engineering` and `business_history` are separate niches with separate
rotation histories and YouTube channel IDs (`YOUTUBE_ENGINEERING_CHANNEL_ID`
and `YOUTUBE_BUSINESS_HISTORY_CHANNEL_ID`). Their disabled example jobs are in
`config/schedule.example.yaml`; the active schedule is not changed. Configure
and authorize each channel independently before enabling its jobs. An existing
deployment must be rebuilt/restarted to pick up code and catalog changes.

The current engineering catalog contains 1,847 candidates, including Howrah
Bridge; the business-history catalog contains 2,461, including Midway Games.
At one unused topic per day these pools are about 5.1 and 6.7 years respectively,
but candidates are not guaranteed to be publishable, unique narratives, or
popular. The catalog snapshots come from Wikidata items with English Wikipedia
articles. The engineering query selects certain direct structure types; the
business query selects enterprises with an end date. An end date can reflect a
merger or other change, **not necessarily a failure or bankruptcy**. Article
availability, facts, image relevance and rights are not independently verified.
The source queries are in `config/niches/story_sources.yaml` and the existing
`python -m niches.refresh_story_catalogs` tool can refresh the catalogs.

`mythology`, `world_history`, and `city_history` use separate YAML catalogs:
including the character fragments, the snapshot contains 1,177 mythology topics,
1,760 history topics, and 19,192 city topics. The original topic IDs are retained. A local
locked history randomly selects an unused topic; the pool repeats only after all
current topics have been rendered. Failed runs do not record a topic. Save
`STATE_DIR` between runs; deleting it loses history.

The expanded snapshot comes from [Wikidata](https://www.wikidata.org/) and
requires an English Wikipedia article. City entries use Wikidata's city class
and subclasses with a country property; world history uses country and region
history classes; mythology uses its mythology class and subclasses. These
classifications and articles are incomplete, change over time, and can include
incorrect or unsuitable entries. They do **not** represent every city, history,
or mythology. `country_ids` are Wikidata claims, including historical or
contested ones, not a verified list of current countries. Review topics and
sources, particularly living traditions, before publication.

Edit `config/niches/<niche>.yaml` to add or remove topics and adjust personas.
Each story topic has a stable `id` and article `title`; optional `wikidata_id`,
`country_ids`, `region`, `culture`, `guidance`, and `categories` supply provenance or editorial
hints. Set `eligible: false` to exclude a topic from generation; eligibility
defaults to true. A catalog can also specify `includes` for named YAML topic fragments. Included topics
share the niche's rotation; matching existing IDs, titles or Wikidata IDs retain
the original topic ID. A topic is excluded if any matching definition is
ineligible; update all matching definitions to re-enable it. Conflicting identities are rejected. Keep existing IDs
unchanged so rotation history remains valid. YAML is
validated on loading. The three data-niche catalogs and personas are also in
`config/niches/`; prompt templates are in `prompts/`. Templates use `$name`
placeholders, which must be preserved; write `$$` for a literal dollar sign.
Logic, API protocols, validation, and credentials remain outside these files.
Changing scene or word-count instructions alone does not change the Python
validation limits.
Timed-overlay placement, continuous-video extensions, and reference-image
directions are also templates. Keep those templates unchanged while resuming a
partially generated continuous video, or later clips may use different guidance.
Continuity AI review prompts are in `prompts/continuity_visual_review.md` and
`prompts/continuity_source_review.md`; their input data is appended after the
template. When AI review is enabled, saved reviews are tied to the rendered
review prompt; after changing a template, or when resuming reviews created
before this binding was added, the run stops for inspection rather than silently
reusing an incompatible review. Inspect provider history before manual recovery.

For custom media backends, `AdvancedVideoAssembler` exposes frame extraction,
storyboard encoding and visual-metric capabilities without exposing FFmpeg
commands. Existing custom implementations must provide these capabilities.
Schedule configuration models live in `config/schedule.py`, with scheduling
logic in `services/scheduler.py` and its command in `cli/schedule.py`.

### Indian-subcontinent topics

The history and mythology catalogs include the `indian_subcontinent` category,
with 963 history and 932 mythology topics, covering both well-known and
lesser-known subjects, including the character catalogs below. Candidate article titles were checked against Wikipedia;
this is not independent historical verification or exhaustive coverage. The
category spans historical cultures
across today's borders; for example, Harappa and Mohenjo-daro are in present-day
Pakistan. This category is a filter within the existing channels, not a new
channel or a claim that all traditions in the region are the same.

```bash
python -m cli.generate world_history --story-category indian_subcontinent --format short --allow-paid-video --max-video-clips 6
python -m cli.generate mythology --story-category indian_subcontinent --format short --allow-paid-video --max-video-clips 6
```

Filtering shares each niche's existing global rotation. A previously generated
topic is not repeated just because a filter is selected. If every topic in the
category has been used while other global topics remain, the pipeline stops
until the global cycle is complete. Ineligible topics do not enter the current
rotation, and existing history is retained if their eligibility changes. A
saved run for an ineligible topic cannot be resumed. Resume with the same `--story-category`
value as the original run. Review historical sources and treat living traditions
respectfully; generated claims are not independently verified.

### Indian historical and mythological figures

The existing channels also include separate character catalogs:
`config/niches/indian_history_figures.yaml` and
`config/niches/indian_mythology_figures.yaml`, with 571 and 789 figures,
respectively. Of the historical figures, one is currently marked ineligible,
leaving 570 eligible in that category. Some Muslim figures were removed based
on Wikipedia's stated religion, categories, or introductions; many articles do
not clearly state religion, so this review cannot guarantee that all have
been excluded.

```bash
python -m cli.generate world_history --story-category indian_history_figures --format long --allow-paid-video
python -m cli.generate mythology --story-category indian_mythology_figures --format long --allow-paid-video
```

These are filters within the same channel-wide rotation, not new channels. The
historical-figure catalog includes only people with a Wikidata death date
precise to at least a year and before 1600; records with no such date or with
conflicting later dates are excluded. Approximate dates can still appear in
Wikidata. This conservative cutoff excludes early-modern and
modern figures from this new catalog, though other existing history topics are
unchanged. Wikidata dates and Wikipedia categories can be inaccurate: review
each subject and source. Indian mythology includes many distinct traditions;
the catalog is not exhaustive. Character candidates come from Wikipedia
categories and Wikidata classifications; the history cutoff uses Wikidata's
recorded dates. These are source claims, not independently verified facts.

By default, for these character stories, long-form duration follows the available evidence:
the prompt aims for 5–10 minutes when supported, but permits shorter or longer
scripts instead of forcing unsupported material. The default source-based script
limit of 30 scenes and `--max-video-clips` still apply. A configured long
duration removes the scene-count cap but still requires enough supported
material and an adequate request limit. Both catalogs use the same Wikipedia
research and visual-mode options as other stories; review the resulting script
and visuals before publishing.

To merge new Wikidata entries into one story catalog:

```bash
python -m niches.refresh_story_catalogs --niche mythology
python -m niches.refresh_story_catalogs --niche world_history
python -m niches.refresh_story_catalogs --niche city_history
python -m niches.refresh_story_catalogs --niche world_trees
```

The public queries are in `config/niches/story_sources.yaml`. Refresh makes
network requests, preserves existing entries, IDs and editorial fields, and adds
new results; it does not remove outdated entries, even if source classifications
change. Nature refreshes can be lengthy and depend on Wikipedia and Wikidata
availability. Tree category imports use direct category pages and skip redirects
or pages without canonical species-ranked Wikidata articles. It rewrites the
selected YAML file and does not preserve YAML comments. Review its diff and results. The
queries may time out or fail; failures are reported rather than silently
substituting a smaller pool. Refresh is manual, not part of video generation.
It updates the selected base catalog, not its included character fragments.

The pipeline fetches one Wikipedia article as research, asks Gemini for an
original paraphrased script and scene prompts, and by default synthesizes
narration and generates a short AI video clip per scene. FFmpeg slows short clips
to cover the complete narration and discards generated clip audio. The optional
native-audio mode uses generated clip audio instead. Images are AI
interpretations, not historical evidence. Articles and generated claims are
not independently fact-checked; research, cultural context, visual accuracy,
rights, and Wikipedia attribution/license requirements need human review.
Source text and URLs are saved with the run; generated upload descriptions
include attribution. This is not a replacement for primary-source research.

**Video generation and Gemini scripts are billable and model access depends on
your account.** Check [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)
and access before running. The clip limit is a count, not a monetary budget.
For standard-length scripts in the default audio mode, `all` generates
25–30 landscape clips plus one portrait clip; source-based and native-audio
runs can need different counts.
Start with a Short:

```bash
python -m cli.generate mythology --format short --allow-paid-video --max-video-clips 6
python -m cli.generate world_history --format short --allow-paid-video --max-video-clips 6
python -m cli.generate city_history --format short --allow-paid-video --max-video-clips 6
```

Video defaults to `VIDEO_PROVIDER=gemini`,
`GEMINI_VIDEO_MODEL=gemini-omni-1.2-flash`, and
`GEMINI_VIDEO_DURATION_SECONDS=10` (3–15 seconds). Text model selection remains
`GEMINI_MODEL`. To add a provider implement `VideoGenerator` and register it in
`VideoGeneratorFactory`; to add a story niche extend `StoryNiche`, add its YAML
catalog, and register it in `NicheFactory`. Requests can fail due to account
availability, quotas, safety filters, or model/API changes.

For an interrupted run, use the same niche and format:

```bash
python -m cli.generate mythology --format short --allow-paid-video --max-video-clips 6 --resume output/mythology/RUN_DIRECTORY
```

Saved clips are reused; missing clips may incur new charges. A provider request
can have been billed even if its response was lost, so retries cannot guarantee
no duplicate charges. Resume refuses when the niche's story history has changed.
Output contains `story_context.json`, `script_blueprint.json`, audio, generated
clips, videos, and approximate subtitles.

After YouTube OAuth and the channel ID are configured, append `--upload-private`
to upload generated outputs privately with synthetic-media disclosure. The
upload is opt-in; it does not publish publicly, schedule jobs, create thumbnails,
or upload caption tracks. Upload markers prevent automatic duplicate retries;
generated videos are checked for compatible encoding and fully decoded before upload.
If an upload fails or its outcome is uncertain, check YouTube Studio before
using `python -m cli.youtube` to finish manually. OAuth may need an initial interactive
authorization. Review the private video before making it public.

## YouTube publishing

Publishing is opt-in; data videos use the separate `python -m cli.youtube` CLI. Story
videos can also use `--upload-private` as described above. To enable it:

1. Install the updated dependencies with `python -m pip install --require-hashes -r requirements.txt`.
2. Enable YouTube Data API v3 in Google Cloud. For public trend lookup, create
   an API key and add `YOUTUBE_API_KEY` to `.env`. Restrict the key to the
   YouTube Data API and keep it private. For channel uploads and management,
   configure the OAuth consent screen (including test users when required),
   and download a **Desktop app**
   OAuth client JSON to `secrets/client_secret.json`.
3. Find each [YouTube channel ID](https://support.google.com/youtube/answer/3250431)
   and add the appropriate values to your existing `.env`:

   ```dotenv
   YOUTUBE_ECONOMICS_CHANNEL_ID=your_economics_channel_id
   YOUTUBE_TECH_SEC_CHANNEL_ID=your_tech_channel_id
   YOUTUBE_SCIENCE_SPACE_CHANNEL_ID=your_space_channel_id
   YOUTUBE_MYTHOLOGY_CHANNEL_ID=your_mythology_channel_id
   YOUTUBE_WORLD_HISTORY_CHANNEL_ID=your_world_history_channel_id
   YOUTUBE_CITY_HISTORY_CHANNEL_ID=your_city_history_channel_id
   YOUTUBE_NOSTALGIA_CHANNEL_ID=your_nostalgia_channel_id
   YOUTUBE_WORLD_LAND_ANIMALS_CHANNEL_ID=your_land_animals_channel_id
   YOUTUBE_WORLD_AQUATIC_ANIMALS_CHANNEL_ID=your_aquatic_animals_channel_id
   YOUTUBE_WORLD_TREES_CHANNEL_ID=your_trees_channel_id
   YOUTUBE_WORLD_BIRDS_CHANNEL_ID=your_birds_channel_id
   YOUTUBE_WORLD_FLOWERS_CHANNEL_ID=your_flowers_channel_id
   ```

   Only the channel you use needs to be configured. `YOUTUBE_CLIENT_SECRETS_FILE`
   and `YOUTUBE_TOKEN_DIR` optionally override the default paths in `secrets/`.
   Keep both client and token files private; custom locations must also be kept
   out of Git. The first command opens a browser for OAuth consent. Choose the
   intended YouTube channel, including the correct Brand Account if applicable.
   The publisher verifies its ID before operating and stores separate
   owner-only token files per niche. It requests the `youtube.force-ssl` scope
   for channel-owned video operations. If a previously saved token authorizes
   the wrong channel, remove that niche's token file and authorize again.

### YouTube OAuth on a headless VPS

The VPS does not need a browser. Authorize on a trusted computer with a browser,
then securely transfer the resulting token. OAuth is still required; an SMTP
app password cannot authorize YouTube. The token grants channel access and
contains refresh credentials, so protect it like a password.

1. On the computer with the browser, complete the Google Cloud and channel ID
   setup above, activate the project's virtual environment, and run:

   ```bash
   python -m cli.youtube --niche economics list
   ```

   Choose the intended channel or Brand Account. Repeat for each niche you
   will schedule, substituting its name. With the default token directory this
   creates `secrets/token_economics.json` for economics. The command lists
   uploads; it does not create, schedule, or publish a video.

2. Transfer each required token over SSH to the VPS. For example, replace
   `VPS_USER`, `VPS_HOST`, and `~/yt-studio` with your own login and deployment
   directory. Verify the SSH host key through your VPS provider before accepting
   it. This example is for a **new destination token** and does not intentionally
   replace an existing one:

   ```bash
   chmod 600 secrets/token_economics.json
   ssh VPS_USER@VPS_HOST 'mkdir -p -m 700 ~/yt-studio/secrets &&
     if test -e ~/yt-studio/secrets/token_economics.json ||
        test -L ~/yt-studio/secrets/token_economics.json; then
       echo "Token already exists; stop and inspect it." >&2; exit 1
     fi' &&
   scp -p secrets/token_economics.json VPS_USER@VPS_HOST:yt-studio/secrets/token_economics.json
   ```

   Run this for each niche, replacing the token filename. Avoid email, chat,
   public storage, Git, and shared folders. Do not copy the whole `.env` or
   `secrets/` directory. The refresh token already contains the OAuth client
   information needed for noninteractive refresh; the Desktop client JSON is
   needed on the trusted computer when authorizing again.

3. On the VPS, configure `secrets/runtime.env` as described in the Docker
   runner instructions below, with the same channel IDs and the default
   `YOUTUBE_TOKEN_DIR=secrets`. The mounted `secrets/` directory must be
   writable by the container user and inaccessible to other users; each token
   must be owner-readable and owner-writable only (`0600`). With the supplied Compose file, run the
   following from the VPS deployment directory to verify economics without
   starting the scheduler:

   ```bash
   APP_UID="$(id -u)" APP_GID="$(id -g)" docker compose --env-file /dev/null \
     run --rm --no-deps --entrypoint python scheduler -c \
     'import os; from config.settings import Settings; from services.youtube_publisher import YouTubePublisher; YouTubePublisher.authorize(Settings(_env_file=os.environ["DATAVIZ_ENV_FILE"]), "economics", allow_interactive=False); print("YouTube authorization OK")'
   ```

   Substitute each niche and use the same numeric user as the scheduler. This
   contacts YouTube, checks the configured channel, and may refresh and rewrite
   the token; it does not generate or upload a video. If authorization fails,
   inspect the error without sharing token contents.

Access tokens are refreshed automatically while their refresh tokens remain
valid. Revoked or expired refresh tokens require interactive authorization on
the trusted computer and a fresh secure transfer. If a stale token on the
computer fails to refresh, move it to a protected backup first so the next
`python -m cli.youtube` command prompts for consent. Before replacing a VPS token, stop
the scheduler and notifier gracefully, preserve the old token securely, and
verify the replacement's owner and permissions; do not overwrite a token while
either process may be refreshing it.

For Google OAuth apps with **External** audience in **Testing** status, Google
states that refresh tokens for these YouTube scopes expire after seven days.
For unattended use, review Google's [audience and publishing status guidance](https://support.google.com/cloud/answer/15549945)
and applicable verification requirements. Google also offers Personal mode for
eligible new single-account apps; its restrictions and availability are
described there. No mode guarantees a token will never be revoked.

### Trend research

The CLI can read public video metadata using the API key; these commands do not
use OAuth and do not download video files:

```bash
# Current most-popular chart in the United States; use IN for India
python -m cli.youtube trending --region US --limit 25

# Optional category filter and next page
python -m cli.youtube trending --region US --category 28 --limit 10
python -m cli.youtube trending --region US --page-token NEXT_PAGE_TOKEN

# Keyword search with view counts; add a date bound for recent uploads
python -m cli.youtube search "AI tools" --region US --order viewCount \
  --published-after 2026-12-01T00:00:00Z --limit 10
python -m cli.youtube search "space discoveries" --region IN --duration short
```

`trending` returns YouTube's current `mostPopular` chart for the selected
region, optionally filtered by category. Both commands return duration
(including seconds), description, tags, category ID, thumbnail, publish date,
channel details, and available view/like/comment counts. Some fields—especially
likes and comments—may be omitted by YouTube. `search` finds keyword matches
and then fetches video details and statistics. Ordering by `viewCount` means
total views, not growth velocity or a guarantee the video is currently going
viral. Search results are metadata only; this project does not download other
creators' videos.

For example, replace `RUN_DIRECTORY` with a completed run directory:

```bash
# Review existing uploads and authorize the economics channel on first use
python -m cli.youtube --niche economics list

# Add or replace the economics channel banner
python -m cli.youtube --niche economics banner --file branding/channel-banners/economics.jpg

# Update a channel description or add its configured channel keywords
python -m cli.youtube --niche economics channel --description "Your channel description"
python -m cli.youtube --niche economics channel --use-description
python -m cli.youtube --niche economics channel --apply-keywords

# Add relevant hashtags to an already-uploaded video
python -m cli.youtube --niche economics hashtags VIDEO_ID

# Upload privately, using the run's title, hook, and source URLs
python -m cli.youtube --niche economics upload \
  --file output/economics/RUN_DIRECTORY/final_longform.mp4 \
  --from-run output/economics/RUN_DIRECTORY \
  --tag economics --tag housing

# Upload with an automatically generated thumbnail
python -m cli.youtube --niche economics upload \
  --file output/economics/RUN_DIRECTORY/final_short.mp4 \
  --from-run output/economics/RUN_DIRECTORY \
  --generate-thumbnail

# Read, update, and explicitly delete a video
python -m cli.youtube --niche economics get VIDEO_ID
python -m cli.youtube --niche economics update VIDEO_ID --description "Updated description"
python -m cli.youtube --niche economics delete VIDEO_ID --confirm VIDEO_ID

# Upload a thumbnail and timed captions separately
python -m cli.youtube --niche economics thumbnail VIDEO_ID --file path/to/thumbnail.png
python -m cli.youtube --niche economics captions VIDEO_ID --file output/economics/RUN_DIRECTORY/subtitles.srt

# Generate a thumbnail from a local video and set it on an existing upload
python -m cli.youtube --niche economics thumbnail VIDEO_ID \
  --generate-thumbnail --from-run output/economics/RUN_DIRECTORY
```

The `banner` command immediately replaces the configured channel's current
banner. It accepts a 16:9 JPEG or PNG of at least 2048×1152 pixels and no more
than 6 MiB; 2560×1440 is recommended. Review the image and channel before
running it, and check the result in YouTube Studio.

The `channel` command updates the selected channel's description and/or adds
the niche's keywords from its plugin manifest. Edit the manifest and use
`--use-description` to apply the saved description, or supply `--description` directly. Either description option
can be combined with `--apply-keywords`. Existing keywords and other writable
branding settings are preserved;
if the combined keywords exceed YouTube's 500-character limit, the command
fails without updating the channel. The description must be nonblank and at
most 1,000 characters. If YouTube does not return the channel's default
language, set it in YouTube Studio before using this command. These are channel
keywords, not video tags, and are not applied until you run the command.

New manual, scheduled, and direct story uploads add up to three visible hashtags
to the video description, using topic matches and niche defaults from the
plugin manifest. Existing description text and hashtags are
preserved. YouTube chooses whether to display description hashtags near the
title. To add them to an existing video, run `hashtags VIDEO_ID`; this updates
the description without uploading the video again. If YouTube does not return
the video's audio language, provide `--audio-language en-US` (or its actual
language). Review the hashtags and description for relevance.

Uploads default to **private**. Set `--privacy public` or `--privacy unlisted`
only when intended. To schedule a private upload for automatic public release,
add `--next-morning` for the next 9:00 AM US Eastern time, or
`--publish-at 2029-07-15T09:00` for a specific Eastern date and time (change
the example date). Eastern daylight saving is applied automatically: 9:00 AM
is 6:30 PM in India during daylight saving time and 7:30 PM otherwise.
Offset-qualified ISO timestamps are also accepted; ambiguous or nonexistent
local times and times less than one minute ahead are rejected. Allow enough
additional time for the video to finish uploading and processing. YouTube permits scheduling only
private videos that have never been published. Use the `update` command with
`--cancel-schedule` to cancel a schedule.

Manual uploads check encoding and fully decode generated files named
`final_short.mp4`, `final_longform.mp4`, or `final_short_compatible.mp4` when
they are alongside `run_metadata.json`. Other files are treated as external
uploads; renaming or moving a generated file bypasses this automatic check.

You can add `--thumbnail path/to/thumbnail.png` and/or `--captions path/to/subtitles.srt`
to `upload`. Alternatively, `--generate-thumbnail` requires `--from-run` and
its `run_metadata.json`; it creates `thumbnail.png` in the run directory before
upload, using the highlight chart for chart videos or a rendered frame for AI
and story videos. It uses the upload title and the appropriate Short or
long-form dimensions. For an `all` run, use the original `final_short.mp4` or
`final_longform.mp4` filename to select the format. This option cannot be
combined with `--thumbnail` and will not overwrite an existing `thumbnail.png`;
pass that file with `--thumbnail` if you want to reuse it.

For an existing upload, `thumbnail VIDEO_ID --generate-thumbnail --from-run ...`
extracts a frame at one second from the local rendered video, adds the saved run
title, and uploads the generated image; it does not upload the video again or use
YouTube Studio's native frame selector. If the run contains both Short and
long-form outputs, add `--video path/to/final_short.mp4` or the long-form path to
choose the matching video. An existing
`thumbnail.png` is not overwritten; reuse it with `thumbnail VIDEO_ID --file ...`.

The publisher waits for YouTube processing; the video ID is
printed immediately after upload, even if a later action fails. If that
happens, check YouTube Studio and retry the failed action rather than
re-uploading. Caption tracks are drafts unless `--publish-captions` (or
`captions ... --publish`) is specified; review the approximate generated
timings first. For an `all` run, use `short_subtitles.srt` for the Short.

Metadata and audio language default to `en-US`; override with `--language` or
`--audio-language`. Set audience and realistic altered/synthetic content
disclosures explicitly with `--made-for-kids` / `--no-made-for-kids` and
`--synthetic-media` / `--no-synthetic-media` where applicable. These are not
inferred from AI assistance. Set each niche's default YouTube category in its
plugin manifest; the initial
values retain Education (`27`) for economics and storytelling, and Science &
Technology (`28`) for tech and space. The scheduler, direct story uploads and
manual uploads use this setting; `--category` overrides it for manual uploads.
IDs must be quoted positive integers and must be valid for your YouTube account.
`--title`, `--description`, and repeated `--tag` values are supported;
`--from-run` titles longer than YouTube's 100-character limit must be
overridden. When updating a video whose audio language YouTube does not return,
specify `--audio-language` explicitly. Review all metadata before publishing.

Video uploads use resumable chunks and retry transient errors within a running
process; interrupted uploads are not resumed across processes. If an upload
fails after transferring data, check YouTube Studio before retrying to avoid
duplicates. See the [current quota documentation](https://developers.google.com/youtube/data/determine_quota_cost)
and YouTube's [synthetic-content disclosure guidance](https://support.google.com/youtube/answer/14328491).
US-language metadata and timing do not guarantee US reach. Keep the channel
country accurate. YouTube upload history is not synchronized to the local topic
history, and comments and playlists use separate APIs.

### Automatic video scheduling

`python -m cli.schedule` can generate `economics`, `tech_sec`, or `science_space` videos
with video, image, or hybrid visuals and charts, as well as storytelling Shorts and long videos, upload them
privately, and schedule them to become public. **Jobs without `review_required`
publish without human review**; automated validation does not establish factual accuracy,
subtitle quality, or publication rights. AI video is billable and requires
explicit opt-in; Gemini scripts can also incur charges. Generated clips may
misrepresent the data. Start with a manually reviewed private video if those
risks are unacceptable.

1. Configure the relevant generation credentials, channel ID, and YouTube
   OAuth as above. Authorize each channel interactively with
   `python -m cli.youtube --niche economics list` (substitute the desired niche).
   Unattended jobs cannot open an OAuth consent browser.
2. Copy the disabled example without overwriting an existing configuration:

   ```bash
   [ -f config/schedule.yaml ] || cp config/schedule.example.yaml config/schedule.yaml
   ```

   This does not update an existing schedule; copy any desired new example
   jobs into it manually. For jobs using a shared music credit, also copy its
   `music_credits` entry and YAML anchor above the jobs.

3. Edit `config/schedule.yaml` using the [key reference](#schedule-key-reference).
   Set `enabled: true` only for jobs you want automatically published. Separate
   jobs for Shorts and long videos can select different topics. Keep channel IDs
   and API keys in the private environment file.

   For an automated data-niche AI-video job, edit its entry, for example:

   ```yaml
   enabled: true
   allow_paid_video: true
   max_video_clips: 6
   thumbnail: true
   ```

   This begins billable generation and schedules public release without review.
   Check the job's channel, timing, credentials, and audience setting first.

4. Preview currently due jobs without generating or uploading:

   ```bash
   python -m cli.schedule --config config/schedule.yaml --dry-run
   ```

   To inspect the next 7 days, local upload stages, and any available live
   transfer ETA without generating, uploading, or calling YouTube:

   ```bash
   python -m cli.schedule --config config/schedule.yaml --status --days 7
   ```

   Time-lapse example jobs are disabled and require `allow_paid_video: true` to
   enable. They upload privately and remain in `awaiting_review` until the
   video, dates, historical claims, continuity, music license and description
   have been reviewed. To approve and schedule an eligible future slot:

   ```bash
   python -m cli.schedule --config config/schedule.yaml \
     --approve-job city_time_machine_short --approve-date YYYY-MM-DD --confirm-approval
   ```

   For Docker, use the same command inside the scheduler container:

   ```bash
   docker compose --env-file /dev/null exec -T scheduler python -m cli.schedule \
     --config /app/config/schedule.yaml --approve-job city_time_machine_short \
     --approve-date YYYY-MM-DD --confirm-approval
   ```

   The date is the slot's local date shown by `--status`. Approval schedules
   the existing private upload; it does not regenerate or re-upload it. If the
   publication time has passed or is too close, it remains private and needs
   manual handling in YouTube Studio. Unapproved slots block later slots for
   the same job until approved or explicitly resolved.

   `--days` accepts 1–90. Planned slots include local, India, and UTC
   publication times and the window in which generation may start; actual
   upload start time depends on generation and processing. Disabled jobs are
   labeled `enabled: false`. Planned slots are not guarantees of publication;
   local records are separate and may differ from YouTube Studio. The summary
   counts open start windows, local stages, and held locks; an open window does
   not mean a job is eligible or will run.

   During a scheduler-managed upload, progress and an approximate transfer ETA
   appear after YouTube reports a completed chunk. Small or slow uploads may
   show no estimate. An estimate is suppressed if the job lock is not held or
   the last progress update is over 60 seconds old. It excludes processing and
   time until public release. Manual `python -m cli.youtube` uploads report progress in
   their own logs, not in this scheduler status.
   `job_lock_held` is a momentary local observation, not a guarantee the runner
   is idle; also check the container processes and logs before restarting.

5. Run periodically using cron or another external scheduler. For example,
   replace the path below and add this line with `crontab -e`:

   ```cron
   */15 * * * * cd /absolute/path/to/yt-studio && ./.venv/bin/python -m cli.schedule --config config/schedule.yaml >> "$HOME/dataviz-scheduler.log" 2>&1
   ```

   Nothing is installed or started automatically. The machine must be awake
   and online; missed windows are not caught up. Check the log and configure
   external monitoring for failure notifications. For cron mail, remove the
   log redirection and configure mail delivery. Tokens can
   expire or be revoked; authorize again interactively when needed. YouTube
   quota, account restrictions, and API errors can prevent publishing.

Per-slot records and per-job locks live under `STATE_DIR/scheduled_uploads/`. Keep this
directory persistent, keep job IDs stable, and do not run the same job from
independent machines without shared locking and state. A lost upload, thumbnail,
or caption response blocks automatic retries and later slots for that job: check YouTube Studio and the saved record
before manual recovery. Scheduling confirmation is retried briefly after the
request and on later invocations while the enabled job's publication time is
still in the future, even after its start window closes. Once the time passes,
YouTube may no longer report the scheduled time; inspect an unconfirmed slot in
Studio rather than assuming it succeeded. If a slot is missed or too close, an uploaded video remains private
and must be scheduled manually. After inspecting and handling the existing
video and any schedule in YouTube Studio, explicitly mark the failed slot
skipped to unblock later dates:

```bash
python -m cli.schedule --config config/schedule.yaml --resolve-job economics_short \
  --resolve-date YYYY-MM-DD --confirm-skip
```

Before upload, the scheduler checks the final MP4 for H.264/yuv420p video and
AAC-LC audio, then decodes both streams completely with FFmpeg. A failed or
interrupted check leaves the slot in `validating`, with the video path saved;
it does not upload or regenerate automatically. Inspect the error and saved
file before manual recovery. This check can add processing time and cannot
guarantee playback on every device or assess visual and narrative quality.

The generated `thumbnail.png` is saved beside the rendered video. Thumbnail
generation failure stops before upload; inspect the saved run and slot state.
An upload failure prevents automatic scheduling; inspect the private video and
thumbnail in YouTube Studio, then handle publication manually before marking
the slot skipped. A failed thumbnail request may have succeeded despite a lost
response.

Use the slot's local date from the state filename. This records the skip; it
does not upload, delete, publish, cancel, or change any YouTube video or
schedule. Do not delete state or blindly re-run: that can create duplicate
uploads or additional Gemini charges. Topic rotation tracks successful local
renders even when a subsequent upload fails.

### Schedule key reference

These keys apply to [`config/schedule.example.yaml`](config/schedule.example.yaml)
and your separate `config/schedule.yaml`. The example jobs are all disabled.

| Key | Purpose |
| --- | --- |
| `poll_seconds` | Top-level interval, in seconds, between `python -m cli.runner` checks. Range: 5–86400; default: 900. It does not configure cron. |
| `music_credits` | Optional top-level mapping for reusable credit text. Define a YAML anchor on each credit and reference it in a job with `music_credit: *anchor_name`; credits are not applied automatically. Match the credit to the job's `music_file`. |
| `jobs` | Top-level list of scheduled jobs. Each item has the keys below. |
| `id` | Unique, stable job identifier used for locks and saved slot state. Use lowercase letters, digits, or underscores; start with a letter. |
| `enabled` | `true` lets the scheduler run the job; `false` skips new runs. Without `review_required`, public release is scheduled without review. Disabling does not cancel in-flight work or YouTube schedules. |
| `niche` | Channel and topic category, such as `world_history`, `economics`, or `food_history`. The corresponding channel credentials must be configured. |
| `format` | `short` for a vertical Short or `long` for a landscape video. |
| `days` | Publication weekdays as a list, using `mon` through `sun`, without duplicates. |
| `time` | Scheduled publication time in local 24-hour `"HH:MM"` format; quote the value. |
| `timezone` | IANA time zone for `days` and `time`, for example `America/New_York`; default: `America/New_York`. |
| `lead_minutes` | Earliest start, in minutes before publication. Range: 2–1440; default: 180. |
| `min_lead_minutes` | Latest start, in minutes before publication. Default: 30; must be at least 2 and less than `lead_minutes`. |
| `motion` | Enables the assembler's motion effect. Video storytelling and storyboard jobs require `false`; image and hybrid storytelling can use `true`. Default: `true`. |
| `burn_captions` | Burns subtitles into the video when `true`; default: `false`. These are separate from uploaded caption tracks. |
| `captions` | YouTube caption track: `none`, `draft`, or `published`; default: `none`. Generated timing is approximate and needs review. |
| `thumbnail` | When `true`, creates and uploads a thumbnail from a video frame and title; default: `false`. |
| `chart_mode` | Optional data treatment: `ai-generated` (video mode only) or `timed-overlay`. Image and hybrid modes render data-backed charts by default. Review charts before publishing. |
| `space_stories` | When `true`, uses the science storytelling catalog instead of the data pipeline. Only valid for `science_space`; video mode requires `motion: false`. Default: `false`. |
| `visual_mode` | `video` (default), `images`, or `hybrid` for data and storytelling niches. |
| `duration_seconds` | Optional per-job storytelling target: 1–60 for Shorts, at least 120 for long videos. Omission retains legacy timing. |
| `allow_paid_video` | Explicit consent for billable video generation. Must be `true` for an enabled video or hybrid job; default: `false`. |
| `allow_paid_images` | Explicit consent for scene images. Must be `true` for an enabled image or hybrid job; default: `false`. |
| `max_images` | Maximum scene-image requests per run; default 31. This is not a dollar cap. |
| `continuous_video` | When `true`, links generated sequences with visual references; default: `false`. Requires Gemini, 3–10 second clips, and paid opt-in. Cannot be combined with `chart_mode` or `storyboard`; continuity is not guaranteed. |
| `continuous_video_max_slowdown` | Per-job maximum visual duration multiplier; default `1.0` disables slowdown. Values greater than `1.0` require `continuous_video: true` and may reduce paid requests. |
| `time_lapse` | Opt into a supported niche's continuous 30–60 second Short; requires video mode, `continuous_video: true`, `motion: false`, slowdown `1.0`, paid consent and `review_required: true`. Default: `false`. |
| `audio_mode` | Time-lapse audio: `narration` (default), `music`, `narration-music`, or `none`. Music-only and silent jobs require `burn_captions: false` and `captions: none`. |
| `music_file` | Local audio path required for music modes. Paths are relative to the scheduler's working directory; Docker includes the example track under `/app/assets/music/`. |
| `music_credit` | Required for music modes; included in the YouTube description. Supply correct attribution, license and modification details for the chosen track. The application cannot verify its license. |
| `review_required` | Upload privately and wait for explicit per-slot approval before scheduling. Required for time-lapse jobs; default: `false`. |
| `max_video_clips` | Maximum video requests per run; default: 6. Too low prevents generation. This is a count, **not a spending cap**. |
| `processing_timeout_seconds` | Maximum time in seconds to wait for YouTube processing before scheduling; default: 1800. |
| `made_for_kids` | Declares the video's YouTube audience: `true` or `false`. If omitted, no explicit audience value is sent. Set it accurately. |
| `tags` | List of YouTube video tags, not channel keywords; default: an empty list. |

Other supported keys, not present in the example jobs:

| Key | Purpose |
| --- | --- |
| `ai_video` | Compatibility flag for video mode; does not select a mode and cannot be combined with image or hybrid modes. |
| `storyboard` | Optional mapping for automated long-form storytelling. Requires `format: long` and `motion: false`; see [AI-video storyboards](#ai-video-storyboards). |
| `storyboard.allow_paid_character_images` | Separate consent for billable character reference images. Must be `true` for an enabled storyboard job; default: `false`. |
| `storyboard.max_character_images` | Maximum number of generated character references per run. Must be positive for an enabled storyboard job; default: 0. This is not a spending cap. |

Allow enough lead time for generation, upload, processing, and the runner
interval. Eastern time follows US daylight saving; ambiguous or nonexistent
local times are rejected. Example times are illustrative, not proven audience
peaks. Custom Shorts thumbnails may be rejected or not displayed by YouTube.

Example `timezone` values:

- India: `Asia/Kolkata`
- Central Europe: `Europe/Berlin` (the EU spans multiple time zones)
- US/Canada Eastern: `America/New_York` or `America/Toronto`

The scheduled `time` is local to the chosen zone. Daylight-saving changes can
affect the corresponding time elsewhere; India does not observe daylight saving.

The example's economics and tech SEC jobs already have video consent set to
`true` but remain disabled. Review permissions before enabling any job. Failed
requests and text generation may still be billed; the video budget does not
cover character-image or scene-image charges. Uploaded AI videos declare synthetic media.

### Manual cleanup of published videos

Cleanup is **manual only**; neither the scheduler nor the Docker runner deletes
output automatically. To configure retention, copy the example without
overwriting an existing file:

```bash
[ -f config/cleanup.yaml ] || cp config/cleanup.example.yaml config/cleanup.yaml
```

Edit `config/cleanup.yaml`: `retention_days` is a nonnegative integer and
defaults to 7. Only `mode: manual` is supported; scheduler mode is rejected.
The cleanup configuration cannot enable deletion or disable safety checks.
The custom file is ignored by Git and excluded from Docker builds. With Compose,
place it in the host `config/` directory, which is mounted into the container.

Run the command in the same environment and with the same output and state paths
used by the scheduler:

```bash
python -m cli.cleanup                              # Preview using config/cleanup.yaml
python -m cli.cleanup --retention-days 30          # Preview with a one-time override
python -m cli.cleanup --config config/cleanup.yaml --apply  # Delete eligible files
```

If the default configuration file is absent, the command reports that it uses
the built-in manual mode and 7-day retention. An explicitly supplied `--config`
must exist. Invalid configuration stops the command even when `--apply` is
present. `--retention-days` overrides the file for that invocation only.
Deletion always requires `--apply`; verify the preview and backups first.

In the running Docker service, use `docker compose exec scheduler python -m cli.cleanup`
with the same options, for example `docker compose exec scheduler python -m cli.cleanup
--config /app/config/cleanup.yaml`. The image must include
the updated cleanup code: rebuild or upgrade it first. The bind-mounted output
files remain on the host.

The command reads scheduler records and checks each video's channel, public
status and publication time with YouTube. Both the recorded schedule time and
YouTube publication time must be older than the retention period. It needs
network access, configured channel IDs, and existing noninteractive OAuth
credentials. An API or credential error stops the command; a preview can refresh
expired OAuth tokens. Runs with missing or uncertain state, shared references,
unconfirmed publication, or held locks are skipped. Runs outside the configured
output directory and manually generated runs without scheduler records are not
cleaned. Reported paths and byte counts cover only recognized generated files.

`--apply` deletes the recorded final video and recognized scene audio, visuals
(including generated storyboard shots and character references),
and charts, including files from Short rewrite attempts. It preserves run
metadata, subtitles, thumbnails, unrelated files, scheduler state and credentials;
it never deletes a YouTube video. Once media files are deleted, the run cannot
be resumed without regenerating them, which can incur charges. Back up originals
and verify the backup yourself before deleting; this command does not create or
verify backups. The job and pipeline locks protect cooperating scheduler and
generation processes, not other manual file operations; don't run cleanup while
manually uploading, editing, or using the same files.

### Docker runner

The Compose service can build locally or run the published GHCR image. It runs
`python -m cli.runner`, which starts a fresh `python -m cli.schedule` check on startup and then after
each `poll_seconds` delay. Checks
run sequentially; a slow job delays the next check and can cause other jobs to
miss their windows. The runner reports invalid configuration and scheduler
failures in its logs and keeps checking; use external log monitoring for
alerts. Optionally set `SCHEDULER_FAILURE_WEBHOOK_URL` in the private runtime
environment to an HTTPS endpoint that accepts JSON POSTs. The payload contains
only `service` and an event (`schedule_config_error`, `scheduler_start_error`,
or `scheduler_failed`); inspect local logs for details. Delivery is best effort,
does not follow redirects, and failures are logged without the URL. Identical
failures are suppressed after a successful notification until recovery; failed
deliveries are retried on the next check. Alerts do not cover manual scheduler
invocations, a stopped runner, or failures outside this process, so retain
external monitoring. Restart the runner after changing its webhook setting.

#### Optional direct email notifications

Email is disabled by default and does not require the webhook. In the private
runtime environment set `NOTIFICATIONS_ENABLED=true`, `SMTP_HOST`, `SMTP_PORT`,
`SMTP_SECURITY` (`starttls` or `tls`), `SMTP_USERNAME`, `SMTP_PASSWORD`,
`SMTP_FROM`, and `SMTP_TO`. Use one email address for each of the last two.
For Gmail, use `smtp.gmail.com`, port `587`, `starttls`, and an app password
from a Google account with two-step verification enabled; availability depends
on the account. Never commit credentials. `.env.example` lists optional polling
and retry settings. SMTP configuration is validated by the notifier, not the
video scheduler.

On the host, activate the virtual environment and use `python -m cli.notifier
--test-email` to send a test, then run `python -m cli.notifier` in a separately
supervised process. For Docker, configure `secrets/runtime.env`, update or build
the image containing the notifier, then use:

```bash
docker compose --profile notifications run --rm notifier --test-email
docker compose --profile notifications up -d notifier
```

Restart the scheduler after enabling notifications so it records events and
heartbeats. Start only one notifier per shared state directory. The notifier
persists a delivery queue in `state/notifications.sqlite3`, retries failed
SMTP deliveries with backoff, and records sent events to avoid ordinary
duplicates. A crash after SMTP accepts a message but before it is recorded can
still send a duplicate. SMTP acceptance does not guarantee inbox delivery.
Protect and back up the state directory; deleting the
queue can replay events still present in scheduler state. Events from slots
processed while notifications were disabled are not backfilled. If the
notifier is temporarily stopped while notifications are enabled, recorded
events remain available for delivery when it restarts.

An upload email means YouTube accepted a **private** video, a schedule email
means YouTube confirmed its scheduled time, and a published email is sent only
after a separate authenticated check confirms the video is public on the
configured channel. The notifier checks no more frequently than the configured
publication interval (15 minutes by default), using existing noninteractive
per-niche OAuth credentials. After seven days, a successful check that still
finds the video non-public sends an unconfirmed-publication alert and stops
checking that video. API or authorization failures are logged and retried.

Job and runner failures are emailed without automatically retrying uncertain
video work; inspect the logs and slot state before resolving a failed slot.
The runner heartbeat is updated independently of long jobs; it shows that the
runner is alive, not that a child job is making progress. The notifier alerts
when the heartbeat stops, including an intentional runner stop, after a startup
grace period. Failures before a slot is created during a manual scheduler
invocation are not captured by the runner. A stopped notifier cannot send
alerts, and a complete machine, network, or SMTP outage cannot reliably be
reported by the same machine:
use independent external monitoring for those failures. Check notifier logs
and restart both processes after changing their settings.

1. Complete the schedule and YouTube authorization steps above. For a headless
   VPS, authorize on a trusted computer and transfer the token as described
   above. Then
   create the mounted directories and a **separate private runtime settings
   file** without overwriting an existing one:

   ```bash
   mkdir -p secrets state output
   [ -f secrets/runtime.env ] || (umask 077; cp .env secrets/runtime.env)
   chmod 600 secrets/runtime.env
   ```

   The container reads `secrets/runtime.env`, not the original `.env`. Edit the
   runtime file for container settings; protect it like `.env`. The same
   `secrets/` directory holds the host-authorized per-niche OAuth tokens and
   must be writable for token refresh. Keep both files and tokens private.
   The default relative `STATE_DIR=state`, `OUTPUT_BASE_DIR=output`, and
   `YOUTUBE_TOKEN_DIR=secrets` map to the supplied volumes; if you change these
   paths, also configure corresponding persistent mounts.

2. Keep jobs disabled while checking the setup. Choose one way to start the
   service from the repository directory:

   **Local build from source:**

   ```bash
   APP_UID="$(id -u)" APP_GID="$(id -g)" docker compose --env-file /dev/null up -d --build
   ```

   **Published image, for example on a VPS:**

   ```bash
   docker compose --env-file /dev/null pull scheduler
   APP_UID="$(id -u)" APP_GID="$(id -g)" docker compose --env-file /dev/null up -d --no-build
   ```

   If the GHCR package is private, run `docker login ghcr.io -u YOUR_GITHUB_USERNAME`
   first, using a classic personal access token with `read:packages` and access
   to the package. The VPS needs the Compose file, a `config/` directory matching
   the published image, private runtime settings and channel OAuth tokens in
   `secrets/`, and persistent `state/` and `output/` directories. Provision these
   securely; credentials are not included in the image. Carry over the existing
   scheduler state when moving a job and stop the old scheduler to avoid
   duplicate generation or uploads.

   Both paths use the same local image tag; a local build replaces that tag
   locally, not in GHCR. Pull again to restore the published image. The published
   image contains committed code from its successful CI run, not uncommitted
   local changes.

   Follow logs for either path:

   ```bash
   docker compose --env-file /dev/null logs -f scheduler
   ```

   Query the running container without interrupting it:

   ```bash
   docker compose --env-file /dev/null exec -T scheduler python -m cli.schedule \
     --config /app/config/schedule.yaml --status --days 7
   ```

   The status command is read-only and does not verify YouTube's current
   schedule; use Studio for the authoritative status. An image from before this
   feature must be rebuilt before the command is available inside it. In-flight
   uploads started by the old image cannot report the new ETA.

   The numeric user must be able to read `config/` and `secrets/runtime.env`
   and write `secrets/`, `state/`, and `output/`. The build excludes local
   credentials and output; they are not baked into the image. Authorize new or
   expired channels interactively on the host. Do not run cron and the
   container against separate copies of the same state.

3. Edit `config/schedule.yaml` and enable the desired jobs when ready for
   automatic public release. The mounted configuration directory and runtime
   settings file are read again for each check; `poll_seconds` changes take
   effect on the next wake-up. Existing process environment variables override
   the runtime settings file; changing container environment variables, code,
   prompts, or image dependencies requires recreating or rebuilding the
   container. Changes to `secrets/runtime.env` do not update the host `.env`.

#### Upgrading the runner

For each published-image upgrade on the VPS, run these steps from the directory
containing `compose.yaml`:

1. Confirm the new default-branch CI run succeeded. Review the current
   scheduler logs and status before stopping; an active check may be generating
   or uploading a video.

   ```bash
   docker compose --env-file /dev/null logs --tail=100 scheduler
   docker compose --env-file /dev/null exec -T scheduler python -m cli.schedule \
     --config /app/config/schedule.yaml --status --days 7
   ```

2. Pull the published image while the existing container continues running.
   If the pull fails, resolve the error before stopping the runner.

   ```bash
   docker compose --env-file /dev/null pull scheduler
   ```

   `latest` refers to the latest *successfully published* image, which might
   not include a new commit until CI completes. To check the image's source
   revision against the expected commit, inspect its OCI revision label:

   ```bash
   docker image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' \
     ghcr.io/tuhinytcs/yt-studio:latest
   ```

3. Gracefully stop the scheduler and check its final logs:

   ```bash
   docker compose --env-file /dev/null stop scheduler
   docker compose --env-file /dev/null logs --tail=100 scheduler
   ```

   Compose allows up to 30 minutes for the current check to finish before
   forcibly stopping it. Confirm the logs show `Runner stopped.`. If the check
   was interrupted or the outcome is uncertain, inspect the saved slot and
   YouTube Studio and use the recovery process below before restarting; do not
   blindly retry an upload.

4. Review the new release's configuration changes and update the mounted
   `config/` files to match the image, preserving your customized schedule and
   other local settings. Back up `secrets/`, `state/`, and `output/` securely
   and retain them across upgrades; they contain credentials, upload history,
   and generated files. Do not delete the state or run the same jobs on another
   scheduler using a separate copy of it.

5. Recreate the service using the pulled image and the host user's IDs, then
   verify it is running and check its logs:

   ```bash
   APP_UID="$(id -u)" APP_GID="$(id -g)" docker compose --env-file /dev/null \
     up -d --no-build --force-recreate scheduler
   docker compose --env-file /dev/null ps
   docker compose --env-file /dev/null logs --tail=100 -f scheduler
   ```

   The runner immediately checks enabled jobs after startup. Use Ctrl+C to
   stop following logs without stopping the container.

For a **local source-build upgrade**, use the same stop, configuration, state,
and verification steps. Instead of pulling, update the source after reviewing
local changes, then use `up -d --build --force-recreate scheduler` with the same
`APP_UID`, `APP_GID`, and `--env-file /dev/null` options. This tags the local
build with the same name as the published image; it does not push to GHCR.

**Live-change limitations:** A job already running keeps its loaded
configuration; disabling it does not stop that run. Changing a job while its
slot is unfinished can require manual recovery because the saved configuration
must still match. Changes do not reschedule or cancel videos already submitted
to YouTube—manage those in Studio or with `python -m cli.youtube`. Stop the container with
`docker compose --env-file /dev/null stop`; it waits for an active check up to
the configured stop grace period. A forced stop or machine outage can leave an
uncertain slot that requires the manual recovery above. Keep the host awake and
online; missed windows are not caught up.

For container-managed state, after inspecting the slot and YouTube Studio, run
the same recovery with the mounted runtime settings:

```bash
APP_UID="$(id -u)" APP_GID="$(id -g)" docker compose --env-file /dev/null run --rm \
  --entrypoint python scheduler -m cli.schedule --config config/schedule.yaml \
  --resolve-job economics_short --resolve-date YYYY-MM-DD --confirm-skip
```

Run the automated tests with:

```bash
python -m pytest
```
