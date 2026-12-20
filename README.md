# yt-studio

Generate data-led YouTube videos from economic indicators, SEC filings, and NASA
exoplanet data. Story channels cover mythology, world
history, city history, nostalgia, and five nature topics with AI-generated video.
Python fetches and calculates the data, Gemini writes a sourced scene-by-scene
script, Edge TTS normally creates narration, Matplotlib renders charts, and
FFmpeg builds a landscape video, subtitles, and a vertical Short.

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
| `world_land_animals` | Wild Earth Atlas, Land Animal Stories, Wild Lives |
| `world_aquatic_animals` | Ocean Life Atlas, Aquatic Lives, Waterworld Wildlife |
| `world_trees` | Tree Atlas, Trees of Earth, Forest Stories |
| `world_birds` | Bird Atlas, Wings of Earth, Birdlife Stories |
| `world_flowers` | Flower Atlas, Blooms of Earth, Wildflower Stories |

Original AI-generated icon concepts for these niches are in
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

Edit [`config/voices.yaml`](config/voices.yaml) to select an Edge TTS voice
for each niche. The included mapping uses the chosen channel voices. Omit a
niche to use `DEFAULT_VOICE`; that variable does not override mapped entries.
Set `VOICE_CONFIG_FILE` to use another YAML file with the same `voices` mapping.
An unreadable or invalid configuration stops generation before research or
script generation. Check available voice IDs with:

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

Generate a video:

```bash
python main.py --niche economics --format short
python main.py --niche tech_sec --format long
python main.py --niche science_space --format short
python main.py --niche economics --format all
```

The positional form `python main.py economics` is also supported and defaults
to `--format all`. `long` creates only the landscape video; `short` creates
only a multi-scene vertical Short; `all` creates both and uses the marked
highlight scene for the Short.

For new renders, optionally enable gentle scene zoom and burned-in subtitles:

```bash
python main.py economics --format short --motion --burn-captions
```

Both options are off by default. `VIDEO_MOTION=true` and `BURN_CAPTIONS=true`
also enable them in `.env`. Caption burning requires FFmpeg's `subtitles`
filter (libass), and adds an encoding pass. The subtitles are estimated from
scene duration, not word-aligned, so review their timing before publishing.
Zoom can crop chart edges slightly. These options also work with `--resume`;
resume reuses saved charts and narration rather than regenerating them.

Progress is logged to the terminal at INFO level by default. Use
`python main.py economics --log-level WARNING` for less output.

The pipeline writes a timestamped directory under `output/<niche>/` containing
the dataset summary, script blueprint, scene charts and audio,
`final_longform.mp4`, `final_short.mp4`, and `subtitles.srt` as applicable.
For `all`, `short_subtitles.srt` contains the highlight subtitles. Subtitles
are approximate and are not burned into the video unless requested.
The script can specify chart date windows and multi-panel comparisons for
individual scenes; panels retain separate units and require the series to be
present in the selected dataset. Scene windows are not inferred from narration,
so review the script and visuals for consistency. An existing run's saved
charts do not gain these new views when resumed.

If assembly fails after all narration and charts have been saved, reuse them
without another Gemini or TTS request:

```bash
python main.py economics --format all --resume path/to/interrupted/run
```

Use the original niche and format. The command rechecks source freshness and
rotation history, then writes outputs in the same directory; existing assembly
outputs there may be overwritten. Older runs without format metadata can be
resumed only as `all` and must include the vertical highlight chart.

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
python main.py science_space --space-stories --format short --allow-paid-video --max-video-clips 6
python main.py science_space --space-stories --story-category black_holes --format short --allow-paid-video --max-video-clips 6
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
unscored candidates use rotation order. The prompt receives the evidence and 52-week range flags
only when there are enough observations; these are not predictions or evidence
of causation.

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
question-or-finding, evidence, and takeaway structure, with a different
audience-focused lens for economics, tech filings, and science. Titles and
viewer relevance must remain grounded in the supplied data; prompts cannot
guarantee accuracy, subscriber conversion, or future audience growth.

For new Gemini-generated scripts, the application appends a short, niche-relevant
subscription invitation to the final scene before saving and synthesizing it.
For `--format all`, it also appends one to the highlighted scene used by the
standalone Short, so that invitation can be heard within the long video. Data
Short rewrites retain the application-added invitation. Existing script length
and audio duration limits still apply. Resumed runs retain their saved scripts
and are not modified; review the final narration before publication.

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
The data pipeline does not include Manim, word-level alignment,
automatic music, or chapters. The scheduler can optionally create a thumbnail
from a chart or video frame and the video title. Review facts, rights, and the final video
before publishing. No niche, RPM, reach, or monetization outcome is guaranteed.

Long-form scripts target 25–30 scenes and 1,350–1,500 spoken words; their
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

### Optional AI video for data niches

The three data niches can use the same provider-neutral video generator as the
storytelling channels. By default this is opt-in and **replaces the charts** with
illustrative AI clips; the numerical source data and narration are unchanged.
Generated footage is not evidence and may contain misleading details or text
despite the prompt, so review it before publishing. Without `--ai-video`, the
existing chart pipeline is unchanged.
New AI-video prompts request photorealistic reconstructions across data and story
niches, but realism and factual accuracy are not guaranteed. Saved data prompts
for TTS runs remain in use on resume; older story runs retain their original
visual directions rather than mixing styles. Story runs stop if saved prompts
no longer match the template; older native-video plans may also refuse to resume
after a prompt change.

```bash
python main.py economics --format short --ai-video --allow-paid-video --max-video-clips 6
python main.py tech_sec --format short --ai-video --allow-paid-video --max-video-clips 6
python main.py science_space --format short --ai-video --allow-paid-video --max-video-clips 6
```

Economics and `tech_sec` support four selectable chart modes:

```bash
python main.py economics --format short --chart-mode chart-only
python main.py economics --format short --ai-video --chart-mode split --allow-paid-video --max-video-clips 6
python main.py economics --format short --ai-video --chart-mode ai-generated --allow-paid-video --max-video-clips 6
python main.py economics --format short --ai-video --chart-mode timed-overlay --allow-paid-video --max-video-clips 6
```

Replace `economics` with `tech_sec` as needed. `chart-only` is the existing
default without `--ai-video`. Without `--chart-mode`, `--ai-video` still
generates footage without charts.

- `split` renders a data-backed full-screen chart for the first 60% of each
  selected data scene, then shows footage for the remaining 40%.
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

The three AI modes affect only scenes selecting a metric or comparison; other
scenes use footage throughout. They fail before paid video requests if no metric
is selected. With `--format all`, the highlight gets a chart only if its scene
selects one. AI modes require TTS and FFmpeg and cannot use `--native-audio` or
`--continuous-video`. Timed overlays save sentence selections in
`chart_cues.json`, tied to the saved script, narration audio and TTS timings;
changes to these inputs are rejected on resume. Text-model and TTS services are also used before video
generation and text requests may incur charges.

For scheduled economics or SEC jobs, set `chart_mode` to one of these values.
The three AI modes additionally require `ai_video: true` and
`allow_paid_video: true`. Scheduled jobs publish without a manual review step: test and
review manually before enabling them. Resume with the same mode, niche, format
and AI-video settings; saved clips and timing selections are reused.
The example schedule selects `chart-only`; for video only, remove `chart_mode`
or set it to `null` and enable paid AI video.

If upgrading an older configuration, remove `hybrid_charts: false`; replace
`hybrid_charts: true` with `chart_mode: split`. The old `--hybrid-charts` CLI
flag is no longer accepted; use `--chart-mode split` when resuming older runs.

Video requests are billable, subject to model availability, and require
`--allow-paid-video`. The clip limit is not a monetary budget. The default
provider is Gemini; configure `VIDEO_PROVIDER`, `GEMINI_VIDEO_MODEL`, and
`GEMINI_VIDEO_DURATION_SECONDS` as described below. Script generation still
uses the configured Gemini text model independently of the video provider. Gemini
video requests use the preview Interactions API with API version `v1beta`.
By default, FFmpeg loops clips to cover Edge TTS narration and discards
generated clip audio.

To resume, pass the same niche, format, `--ai-video`, and provider settings
alongside `--allow-paid-video` and `--resume OUTPUT_DIR`. Saved clips are reused;
missing clips may incur new charges. A lost provider response may have been
billed even if no clip was saved. Source freshness and history are rechecked
before resuming. For manual YouTube uploads, review whether synthetic-media
disclosure is required and use the `youtube.py` disclosure option.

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
calendar month. `schedule.py --status` shows the current month's reserved
estimate, not the actual bill. Back up this ledger and do not delete or edit it
to bypass a limit; inspect provider billing and uncertain operations first.

This is **not a provider billing cap**: it cannot account for input/text charges,
taxes, provider retries, pricing changes, actual billing rules, requests from
other applications or processes using a different state directory, or charges
after a ledger reset. Set provider-side budgets/alerts as well and monitor
actual billing. The existing clip limit and paid consent still apply.

### Continuous AI video with TTS

For longer videos, `--continuous-video` uses the same Edge TTS voice across
scenes and generates enough visual footage to cover each scene's narration:

```bash
python main.py economics --format long --ai-video --continuous-video --allow-paid-video --max-video-clips 80
python main.py world_birds --format long --continuous-video --allow-paid-video --max-video-clips 80
```

The mode uses Gemini's Interactions API and requires
`GEMINI_VIDEO_DURATION_SECONDS` between 3 and 10. It extends each sequence
up to 30 seconds, then starts another using the last frame as a visual reference.
Scene boundaries and sequence boundaries use visual fades; TTS audio is not
crossfaded or divided at video-request boundaries. Reference images and
extensions improve continuity but cannot guarantee the same subject, style,
motion or factual accuracy. Gemini clip audio is discarded.

The clip limit counts **every generation and extension request**, including
highlight clips for `--format all`. After narration is synthesized, the run
logs a rough 720p output-cost range based on the published rate of $0.069504 per
second; input tokens, retries, taxes, changes in pricing and actual provider
billing are not included. It is not a spending limit. Review
[current pricing](https://aistudio.google.com/docs/pricing#gemini-omni-1.2-flash)
before running. Interaction IDs, generated sequences and the plan are saved
locally for resume; the provider also stores interactions subject to its
retention policy. An interrupted or unrecorded response may still be billed.

Resume with `--continuous-video`, the original format, model, duration and
`--allow-paid-video`; data niches also require `--ai-video`. Missing narration
or interaction metadata after sequence generation must be inspected rather than
silently regenerated. A pending-request marker stops automatic retries after an
ambiguous or interrupted provider request; check billing and the saved media
before deciding whether to remove the marker and retry. The mode expects an
extension response to contain the complete extended sequence; unexpected lengths
stop the run for inspection.
`--continuous-video` cannot currently be combined with `--native-audio`.

Captions in this mode use Edge TTS sentence timing metadata and spoken text;
long sentences are divided proportionally. They are **not a transcription**,
so review the narration and captions before publishing. The existing independent
clip and native-audio modes are unchanged.

### Native audio for AI video

Use `--native-audio` to request spoken narration in Gemini-generated clips
instead of Edge TTS. Data niches also require `--ai-video`; storytelling niches
already use AI video. All video requests remain billable:

```bash
python main.py economics --format short --ai-video --native-audio --allow-paid-video --max-video-clips 6
python main.py mythology --format short --native-audio --allow-paid-video --max-video-clips 6
python main.py economics --format long --ai-video --native-audio --allow-paid-video --max-video-clips 80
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
and, for data niches, `--ai-video`, along with `--allow-paid-video` and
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
python main.py nostalgia --format short --allow-paid-video --max-video-clips 6
python main.py nostalgia --story-category food --format long --allow-paid-video
python main.py nostalgia --story-category decade_1970s --format short --allow-paid-video --max-video-clips 6
python main.py nostalgia --story-category region_uk_ireland --format short --allow-paid-video --max-video-clips 6
```

The ten subject categories are `childhood`, `food`, `shops`, `celebrations`,
`home`, `school`, `media`, `travel`, `crafts`, and `community`. Decade filters
run from `decade_1950s` through `decade_1990s`; region filters are `region_us`,
`region_uk_ireland`, and `region_continental_europe`. Select one category per
run. An exhausted category cannot repeat until the global topic cycle resets.
Unsupported candidates are not recorded, so they can prevent that cycle from
ever exhausting. Keep `STATE_DIR` persistent to preserve rotation.

Story videos use billable AI video generation and require `--allow-paid-video`;
script generation may also incur charges. The scheduler can optionally publish
nostalgia Shorts without manual review as described below. For an optional
private upload instead, configure `YOUTUBE_NOSTALGIA_CHANNEL_ID`, complete
YouTube OAuth, and add `--upload-private`; this does not schedule publication.

## Nature channels

Five storytelling niches cover nature worldwide:

| Niche | Topics |
| --- | ---: |
| `world_land_animals` | 135,263 |
| `world_aquatic_animals` | 27,464 |
| `world_trees` | 5,535 |
| `world_birds` | 12,140 |
| `world_flowers` | 39,380 |

These catalogs combine curated entries with Wikidata species having English
Wikipedia articles. They are not exhaustive: land animals include many insects,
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
may produce shorter videos. Short-form timing rules still apply. Taxonomy and
conservation information can change.

```bash
python main.py world_land_animals --format short --allow-paid-video --max-video-clips 6
python main.py world_aquatic_animals --format short --allow-paid-video --max-video-clips 6
python main.py world_trees --format short --allow-paid-video --max-video-clips 6
python main.py world_birds --format short --allow-paid-video --max-video-clips 6
python main.py world_flowers --format short --allow-paid-video --max-video-clips 6
```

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

### Indian-subcontinent topics

The history and mythology catalogs include the `indian_subcontinent` category,
with 1,152 history and 932 mythology topics, covering both well-known and
lesser-known subjects, including the character catalogs below. Candidate article titles were checked against Wikipedia;
this is not independent historical verification or exhaustive coverage. The
category spans historical cultures
across today's borders; for example, Harappa and Mohenjo-daro are in present-day
Pakistan. This category is a filter within the existing channels, not a new
channel or a claim that all traditions in the region are the same.

```bash
python main.py world_history --story-category indian_subcontinent --format short --allow-paid-video --max-video-clips 6
python main.py mythology --story-category indian_subcontinent --format short --allow-paid-video --max-video-clips 6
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
`config/niches/indian_mythology_figures.yaml`, with 816 and 789 figures,
respectively. Of the historical figures, 150 are currently marked ineligible,
leaving 666 eligible in that category.

```bash
python main.py world_history --story-category indian_history_figures --format long --allow-paid-video
python main.py mythology --story-category indian_mythology_figures --format long --allow-paid-video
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

For these character stories, long-form duration follows the available evidence:
the prompt aims for 5–10 minutes when supported, but permits shorter or longer
scripts instead of forcing unsupported material. The existing limit of 30 scenes
and `--max-video-clips` still apply. Short-format length requirements remain
unchanged. Both catalogs use the same Wikipedia research and paid-video workflow
as other stories; review the resulting script and visuals before publishing.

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
narration and generates a short AI video clip per scene. FFmpeg loops clips to
cover the complete narration and discards generated clip audio. The optional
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
python main.py mythology --format short --allow-paid-video --max-video-clips 6
python main.py world_history --format short --allow-paid-video --max-video-clips 6
python main.py city_history --format short --allow-paid-video --max-video-clips 6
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
python main.py mythology --format short --allow-paid-video --max-video-clips 6 --resume output/mythology/RUN_DIRECTORY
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
if an upload fails or its outcome is uncertain, check YouTube Studio before
using `youtube.py` to finish manually. OAuth may need an initial interactive
authorization. Review the private video before making it public.

## YouTube publishing

Publishing is opt-in; data videos use the separate `youtube.py` CLI. Story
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

### Trend research

The CLI can read public video metadata using the API key; these commands do not
use OAuth and do not download video files:

```bash
# Current most-popular chart in the United States; use IN for India
python youtube.py trending --region US --limit 25

# Optional category filter and next page
python youtube.py trending --region US --category 28 --limit 10
python youtube.py trending --region US --page-token NEXT_PAGE_TOKEN

# Keyword search with view counts; add a date bound for recent uploads
python youtube.py search "AI tools" --region US --order viewCount \
  --published-after 2026-12-01T00:00:00Z --limit 10
python youtube.py search "space discoveries" --region IN --duration short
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
python youtube.py --niche economics list

# Add or replace the economics channel banner
python youtube.py --niche economics banner --file branding/channel-banners/economics.jpg

# Upload privately, using the run's title, hook, and source URLs
python youtube.py --niche economics upload \
  --file output/economics/RUN_DIRECTORY/final_longform.mp4 \
  --from-run output/economics/RUN_DIRECTORY \
  --tag economics --tag housing

# Upload with an automatically generated thumbnail
python youtube.py --niche economics upload \
  --file output/economics/RUN_DIRECTORY/final_short.mp4 \
  --from-run output/economics/RUN_DIRECTORY \
  --generate-thumbnail

# Read, update, and explicitly delete a video
python youtube.py --niche economics get VIDEO_ID
python youtube.py --niche economics update VIDEO_ID --description "Updated description"
python youtube.py --niche economics delete VIDEO_ID --confirm VIDEO_ID

# Upload a thumbnail and timed captions separately
python youtube.py --niche economics thumbnail VIDEO_ID --file path/to/thumbnail.png
python youtube.py --niche economics captions VIDEO_ID --file output/economics/RUN_DIRECTORY/subtitles.srt

# Generate a thumbnail from a local video and set it on an existing upload
python youtube.py --niche economics thumbnail VIDEO_ID \
  --generate-thumbnail --from-run output/economics/RUN_DIRECTORY
```

The `banner` command immediately replaces the configured channel's current
banner. It accepts a 16:9 JPEG or PNG of at least 2048×1152 pixels and no more
than 6 MiB; 2560×1440 is recommended. Review the image and channel before
running it, and check the result in YouTube Studio.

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
inferred from AI assistance. The default category is Education (`27`) for
economics and history, and Science & Technology (`28`) for tech and space; use `--category` to change
it. `--title`, `--description`, and repeated `--tag` values are supported;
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

`schedule.py` can generate `economics`, `tech_sec`, or `science_space` videos
with charts or optional AI video, as well as storytelling Shorts, upload them
privately, and schedule them to become public. **An enabled job publishes
without human review**; automated validation does not establish factual accuracy,
subtitle quality, or publication rights. AI video is billable and requires
explicit opt-in; Gemini scripts can also incur charges. Generated clips may
misrepresent the data. Start with a manually reviewed private video if those
risks are unacceptable.

1. Configure the relevant generation credentials, channel ID, and YouTube
   OAuth as above. Authorize each channel interactively with
   `python youtube.py --niche economics list` (substitute the desired niche).
   Unattended jobs cannot open an OAuth consent browser.
2. Copy the disabled example without overwriting an existing configuration:

   ```bash
   [ -f config/schedule.yaml ] || cp config/schedule.example.yaml config/schedule.yaml
   ```

3. Edit `config/schedule.yaml`. Set `enabled: true` only for jobs you want
   automatically published. Each job has a unique, stable `id` and these
   settings:

   - `poll_seconds` is a top-level runner setting (5–86400, default 900). It
     controls `runner.py`, not cron.
   - `niche`: any registered niche in the example. Data niches support `short`
     or `long`; storytelling niches support only `short` in the scheduler.
     Add separate jobs with different IDs for different formats.
   - `days`: publication weekdays (`mon` through `sun`); `time`: local
     24-hour `HH:MM`; `timezone`: an IANA zone such as `America/New_York`.
     For example, use `days: [sat]` and `time: "11:58"`, not
     `time: "Sat 11:58 EST"`.
     The example Shorts use illustrative US–EU overlap times, not proven
     audience peaks. Eastern local time automatically follows US daylight saving;
     Europe changes clocks on different dates, so its corresponding time can
     differ by an hour during those transition weeks. Ambiguous or nonexistent
     daylight-saving times are rejected.
   - `lead_minutes`: begin within this many minutes before publication (2–1440);
     `min_lead_minutes`: stop starting jobs this close to publication. The
     latter must be at least 2 and less than `lead_minutes`. Allow enough time
     for generation, upload, processing, and the runner interval.
   - `motion`, `burn_captions`: visual options; `captions`: `none`, `draft`,
     or `published`. Generated subtitle timing is approximate; review it before
     enabling published captions. Storytelling jobs require `motion: false`.
   - `thumbnail`: set `true` to generate a PNG using the title and either a chart
     or, for AI video and storytelling jobs, a frame from the rendered video.
     The scheduler uploads it after processing, before scheduling. It defaults
     to `false` for existing configurations; every disabled example sets it to
     `true`. Shorts use a 9:16 image; long-form videos use 16:9. YouTube may
     reject or not display custom Shorts thumbnails; an upload error prevents
     automatic scheduling. Account eligibility also applies.
   - `ai_video`: set to `true` for a data job to replace charts with generated
     clips; it defaults to `false`. Storytelling jobs always use AI video and
     must leave this setting `false`.
   - `chart_mode`: optional for economics and `tech_sec`: `chart-only`, `split`,
     `ai-generated`, or `timed-overlay`. The last three require `ai_video: true`
     and paid consent. Model
     charts and timed overlays require human review before publication.
   - `space_stories`: optional `science_space` storytelling mode, default
     `false`. For a scheduled story Short, set this to `true`, `motion: false`,
     `ai_video: false`, and `allow_paid_video: true`. It selects from the full
     story catalog; scheduler category filtering is not supported. Enabling
     the job makes it automatically schedule for public release without review.
   - `allow_paid_video`: set to `true` explicitly to enable an AI video or
     storytelling job. `max_video_clips` limits generated clips per run
     (default 6); setting it too low can prevent generation. It is not a
     spending cap: failed requests may still be billed and text generation can
     incur charges. AI video uploads declare synthetic media to YouTube. The
     example leaves every job disabled and paid opt-in off. Configure the video
     provider, model, and credentials as in the optional AI-video section;
     Docker uses its separate runtime settings file.
   - `processing_timeout_seconds`, `made_for_kids`, and `tags`: YouTube
     processing timeout, audience declaration, and metadata tags. Use an
     accurate audience declaration. The example tags are video upload tags, not
     channel keywords; review relevance for each video and add channel keywords
     separately in YouTube Studio if desired. Channel IDs and API keys remain in `.env`.

   For an automated data-niche AI-video job, edit its entry, for example:

   ```yaml
   enabled: true
   ai_video: true
   allow_paid_video: true
   max_video_clips: 6
   thumbnail: true
   ```

   This begins billable generation and schedules public release without review.
   Check the job's channel, timing, credentials, and audience setting first.

4. Preview currently due jobs without generating or uploading:

   ```bash
   python schedule.py --config config/schedule.yaml --dry-run
   ```

   To inspect the next 7 days, local upload stages, and any available live
   transfer ETA without generating, uploading, or calling YouTube:

   ```bash
   python schedule.py --config config/schedule.yaml --status --days 7
   ```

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
   time until public release. Manual `youtube.py` uploads report progress in
   their own logs, not in this scheduler status.
   `job_lock_held` is a momentary local observation, not a guarantee the runner
   is idle; also check the container processes and logs before restarting.

5. Run periodically using cron or another external scheduler. For example,
   replace the path below and add this line with `crontab -e`:

   ```cron
   */15 * * * * cd /absolute/path/to/yt-studio && ./.venv/bin/python schedule.py --config config/schedule.yaml >> "$HOME/dataviz-scheduler.log" 2>&1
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
python schedule.py --config config/schedule.yaml --resolve-job economics_short \
  --resolve-date YYYY-MM-DD --confirm-skip
```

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

### Docker runner

The Compose service builds the image and runs `runner.py`, which starts a fresh
`schedule.py` check on startup and then after each `poll_seconds` delay. Checks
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

1. Complete the schedule and host-side YouTube authorization steps above. Then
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

2. Keep the example jobs disabled while checking the setup, then build and
   start the service:

   ```bash
   APP_UID="$(id -u)" APP_GID="$(id -g)" docker compose --env-file /dev/null up -d --build
   docker compose --env-file /dev/null logs -f scheduler
   ```

   Query the running container without interrupting it:

   ```bash
   docker compose --env-file /dev/null exec -T scheduler python schedule.py \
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

**Live-change limitations:** A job already running keeps its loaded
configuration; disabling it does not stop that run. Changing a job while its
slot is unfinished can require manual recovery because the saved configuration
must still match. Changes do not reschedule or cancel videos already submitted
to YouTube—manage those in Studio or with `youtube.py`. Stop the container with
`docker compose --env-file /dev/null stop`; it waits for an active check up to
the configured stop grace period. A forced stop or machine outage can leave an
uncertain slot that requires the manual recovery above. Keep the host awake and
online; missed windows are not caught up.

For container-managed state, after inspecting the slot and YouTube Studio, run
the same recovery with the mounted runtime settings:

```bash
APP_UID="$(id -u)" APP_GID="$(id -g)" docker compose --env-file /dev/null run --rm \
  --entrypoint python scheduler schedule.py --config config/schedule.yaml \
  --resolve-job economics_short --resolve-date YYYY-MM-DD --confirm-skip
```

Run the automated tests with:

```bash
python -m pytest
```
