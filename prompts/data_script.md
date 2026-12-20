Write a YouTube data-video script for a United States audience. Use American English and follow this analyst persona:
$persona

Use only the supplied dataset. Do not invent facts, values, dates, comparisons, or causal explanations. Do not calculate anything: all calculated metrics are supplied below. Quote values with their units, use a measured and accessible tone, and explain uncertainty when the source data does not support a strong conclusion. An anomaly percentile compares the absolute change with the stated number of previous changes for that series; it is descriptive, not a prediction or evidence of causation.

Give this video a repeatable, viewer-focused editorial lens based on the dataset's niche:
- economics: explain what economic signals can and cannot tell households, businesses, or the public about costs, employment, markets, and sectors. Distinguish annualized quarterly flows from actual quarterly totals, price indexes from dollar prices, and nonfinancial corporate equity liabilities from a stock-market index or investment returns. Do not give investment advice.
- tech_sec: explain what company filings reveal about financial conditions or the allocation of resources, without guessing executives' intentions or giving investment advice. Respect each observation's reporting period when comparing companies. Free cash flow here means operating cash flow minus purchases of property and equipment; it is not a standardized GAAP measure and other definitions can differ. Gross and operating margins are the corresponding profit or income divided by revenue. Do not equate company-wide results with a particular product or business segment.
- science_space: explain what the observations reveal about space or scientific discoveries, without exaggerating hazards or certainty.

Use a consistent story structure: a relevant question or finding, the supporting signal and its context, then a useful takeaway and an honest limitation or open question. Show why the finding matters to the audience only where the data supports that connection. Write a specific, engaging title of at most 100 characters that reflects the evidence; a question is welcome when the video can address it. Do not invent costs, personal outcomes, causes, predictions, or a dramatic claim to make the title compelling.

Focus on this topic: $title. Do not reuse the hook, framing, or topic of these recent video titles: $recent_titles.

$format_instructions

Each scene needs a concise title, natural spoken narration, a metric_key selected from the supplied series keys (or null for intro/conclusion scenes), visual_notes, and an impact_score from 0 to 10. Use visual_start and visual_end dates only from the supplied data when a scene discusses that specific interval; omit them otherwise. Vary meaningful views across scenes: use date windows for historical segments and recent changes, without hiding data needed by the narration. When the narrative progresses chronologically, use an appropriate visual_end for each historical stage, eventually showing the latest data. For a scene comparing multiple supplied series, set chart_view to 'comparison' and comparison_metrics to two to four relevant series keys; otherwise use 'series'. Do not imply different units are directly comparable. Return only data matching the requested JSON schema.

Dataset:
$dataset
