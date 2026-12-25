# ViVidEvent dataset

`dataset_version 0.1` · `schema_version 0.2`

[Back to the project README](../README.md) (overview, counts, source and license).

```
dataset/
├── manifest/dataset_metadata.json
├── pipeline/
├── prompts/
└── reports/
```

## Data layers

```
00_raw_videos → 01_whisper → 02_grouped → 03_grouped_revised → 04_corrected
              → 05_event_summarized → 06_transcript_summarized
              → 07_event_keywords → 08_transcript_keywords (final)
```

| Stage | What it does | Method | Kaggle slug | Pinned |
|---|---|---|---|---|
| `00_raw_videos` | Source MP4 | none | per group, see `groups.<id>.slug` | 1 |
| `01_whisper` | Word-level transcript | Demucs `mdx_extra` + Whisper large-v3 | `halett/collected-video-transcripts` | 4 |
| `02_grouped` | Groups segments into events | Gemini 3.6 Flash | `halett/collected-event-transcripts` | 1 |
| `03_grouped_revised` | Fixes boundaries, adds tags | Manual revision | `halett/revised-event-transcripts` | 2 |
| `04_corrected` | Fixes text, keeps content events | Gemini 3.6 Flash | `thuyhalt/corrected-event-transcripts` | 1 |
| `05_event_summarized` | Summary per event | Gemini 3.6 Flash | `thuyhalt/summarized-event-transcripts` | 2 |
| `06_transcript_summarized` | Summary per video | Gemini 3.6 Flash | `halett/summarized-transcripts` | 6 |
| `07_event_keywords` | Keywords per event | Gemini 3.6 Flash | `halett/event-keyword-transcripts` | 6 |
| `08_transcript_keywords` | Keywords per video | Gemini 3.6 Flash | `halett/transcript-keyword-transcripts` | 3 |

Auxiliary datasets:

| Dataset | Content | Slug | Pinned |
|---|---|---|---|
| `aux_map_keyframes` | Keyframe map CSVs from the organizers | `halett/map-keyframes` | 1 |
| `aux_whisper_metadata` | Aggregated Whisper metadata | `halett/metadata-whisper-transcripts` | 2 |
| `aux_map_video_topic` | Video to topic mapping | `thuyhalt/map-video-topic` | 1 |

Dataset URLs follow `https://www.kaggle.com/datasets/{slug}`. Use the pinned versions for reproducibility. Full details are in `dataset/manifest/dataset_metadata.json`.

**Keyframes.** 1,471 keyframe CSVs are in scope. 1,439 match a video and 32 (in L25-a) have none. The layers above include keyframe maps, not keyframe images.

## Schema

### Final record (stage 08)

One record per video, keyed by `video_id` (for example `L01_V001`).

| Field | Type | Notes |
|---|---|---|
| `group_status` | string | `success` or `empty` |
| `correct_status` | string | `success` or `skipped` |
| `summary_status` | string | `success` or `skipped` |
| `transcript_summary_status` | string | `skipped` for news and empty videos |
| `transcript_summary` | string or null | `""` for news, `null` for empty videos |
| `event_keywords_status` | string | `success` or `skipped` |
| `transcript_keywords_status` | string | `skipped` for news and empty videos |
| `transcript_keywords` | list[string] | `[]` for news, **absent** for empty videos |
| `events` | list[event] | `[]` for empty videos |

Each event has `text`, `summary`, `summary_status`, `keywords` and `keywords_status`.

### Recovering timestamps

Final events have no `start`, `end`, `event_id` or `seg_lst`. The i-th final event matches the i-th event of `03_grouped_revised` after removing those tagged `intro/outro` or `ads`. An event without a tag counts as content.

```python
def attach_timestamps(final_events, revised_events):
    content = [e for e in revised_events
               if e.get("tag") not in ("intro/outro", "ads")]
    assert len(content) == len(final_events), "event count mismatch"
    keys = ("event_id", "start", "end", "seg_lst")
    return [{**f, **{k: r[k] for k in keys}}
            for f, r in zip(final_events, content)]
```

### Loading

```python
import json
from pathlib import Path

import kagglehub

def load(slug, version, video_id):
    root = Path(kagglehub.dataset_download(f"{slug}/versions/{version}"))
    prefix = video_id.split("_V")[0].lower()
    path = (root / f"videos-{prefix}-whisper" / "transcripts"
            / f"{video_id}_transcript.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get(video_id, data)

vid = "L26_V001"
final = load("halett/transcript-keyword-transcripts", 3, vid)
revised = load("halett/revised-event-transcripts", 2, vid)
events = attach_timestamps(final["events"], revised["events"])
```

### Linking events to keyframes

Join an event's `[start, end]` with the timestamp column of the video's keyframe CSV. The CSV path depends on the source:

```
map-keyframes-{source}/map-keyframes/{video_id}.csv    # source: aic23-b1, aic23-b2, aic25-b1
```

**TODO:** document the CSV columns, and confirm that event times and keyframe times share the same time base.

## Build from scratch

An exact rebuild is not possible: stage 03 was revised by hand and LLM outputs can vary between runs. To reproduce the released data, download the pinned versions. To re-run the pipeline:

1. **Get the videos** from the per-group Kaggle datasets (178.76 GB).
2. **Transcribe (01).** Separate vocals with Demucs `mdx_extra`, then run faster-whisper with these settings:
   - `large-v3`, `language="vi"`, `compute_type="float16"`, `beam_size=5`, `temperature=0.0`
   - `word_timestamps=True`, `condition_on_previous_text=False`
   - `no_speech_threshold=0.6`, `log_prob_threshold=-1.0`, `compression_ratio_threshold=2.4`
   - VAD on: `min_silence_duration_ms=500`, `speech_pad_ms=200`
   - Drop segments with `no_speech_prob >= 0.6` or matching the like/share/subscribe regex, then number the segments.
3. **Group (02)** with `dataset/prompts/02_group_events_{topic}.txt`. A result is accepted only if it covers every segment in order (up to 3 attempts).
4. **Revise (03).** Use the published dataset. Changes are listed in `change_report.xlsx`.
5. **Correct (04)** in batches of 10 events (up to 3 attempts). Drop `intro/outro` and `ads`.
6. **Summarize (05, 06).** One call per event (up to 3 attempts), then one per non-news video (up to 5 attempts).
7. **Extract keywords (07, 08).** Stage 07 uses `dataset/prompts/07_get_event_keywords_{topic}.txt`. Stage 08 runs on non-news videos only.

Stages 05–08 call the LLM only when `correct_status = success`.

**TODO:** add the repository link, script or notebook names, environment file and run commands.

### Recorded cost

| Stage | Hours | USD |
|---|---|---|
| 01 (GPU) | 85.3 | not recorded |
| 02 | 26.1* | 22.91 |
| 04 | 20.1* | 53.64 |
| 05 | 56.0* | 133.93 |
| 06 | 0.9 | 7.02 |
| 07 | 55.8* | 133.41 |
| 08 | 0.6 | 5.98 |
| **LLM total** | **159.5** | **356.89** |

\* Includes sleep between API calls, so it overstates processing time. Hours are cumulative, not wall-clock.

## Known limitations

**Coverage**

- `L25_V029.mp4` is a broken file and has no transcript.
- 37 videos with a transcript file have no speech segments, so they have no events. Speech-only retrieval cannot find them or `L25_V029`.
- 32 keyframe CSVs in L25-a have no matching video.
- News (45.7%) and cooking (34.6%) dominate the dataset.

**Annotation quality**

- Transcripts may contain recognition errors, especially for names and numbers.
- Summaries and keywords are LLM-generated. Human verification is not documented.
- A `success` status means processing completed, not that the content is correct.
- Stage 04 only logs a warning when the corrected/original length ratio falls outside 0.6–1.3.

**Schema**

- The final record drops timestamps, so it depends on stage 03 and event order.
- News videos have no video-level summary or keywords.