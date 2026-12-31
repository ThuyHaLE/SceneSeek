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

```mermaid
flowchart TD
    raw[("00_raw_videos<br/>1,439 MP4")]
    raw --> s01["01_whisper<br/>Demucs + Whisper large-v3"]
    s01 --> s02["02_grouped<br/>Gemini: group segments into events"]
    s02 --> s03["03_grouped_revised<br/>Manual boundary fixes + tags"]

    subgraph TEXT["Text branch"]
        s04["04_corrected<br/>Fix text, keep content only"]
        s05["05_event_summarized<br/>Summary per event"]
        s06["06_transcript_summarized<br/>Summary per video"]
        s07["07_event_keywords<br/>Keywords per event"]
        s08[("08_transcript_keywords<br/>Final record")]
        s04 --> s05 --> s06 --> s07 --> s08
    end

    subgraph KF["Keyframe branch"]
        k04["04_event_keyframes<br/>PySceneDetect, all tags kept"]
        k05["05_keyframe_noise<br/>Qwen2-VL, optional"]
        k04 -.-> k05
    end

    s03 --> s04
    s03 --> k04
    raw --> k04
    mapkf[/"aux_map_keyframes"/] --> k04
    s01 --> meta[/"aux_whisper_metadata"/]
    meta --> k04

    s08 <-.->|"join on video_id + content event order"| k04
```

`04_corrected` and `04_event_keyframes` are parallel branches of stage 03. `04_event_keyframes` also reads the source videos, `aux_map_keyframes` and `aux_whisper_metadata`.

| Stage | What it does | Method | Kaggle slug | Pinned |
|---|---|---|---|---|
| `00_raw_videos` | Source MP4 | none | private, not redistributed | 1 |
| `01_whisper` | Word-level transcript | Demucs `mdx_extra` + Whisper large-v3 | `halett/collected-video-transcripts` | 4 |
| `02_grouped` | Groups segments into events | Gemini 3.6 Flash | `halett/collected-event-transcripts` | 1 |
| `03_grouped_revised` | Fixes boundaries, adds tags | Manual revision | `halett/revised-event-transcripts` | 2 |
| `04_corrected` | Fixes text, keeps content events | Gemini 3.6 Flash | `thuyhalt/corrected-event-transcripts` | 1 |
| `04_event_keyframes` | Keyframes per event and per video | PySceneDetect `ContentDetector` | see below | see below |
| `05_event_summarized` | Summary per event | Gemini 3.6 Flash | `thuyhalt/summarized-event-transcripts` | 2 |
| `05_keyframe_noise` | Flags transition effects on keyframes | Qwen2-VL-7B-Instruct (4-bit) | `halett/noise-keyframe-annotation` | 2 |
| `06_transcript_summarized` | Summary per video | Gemini 3.6 Flash | `halett/summarized-transcripts` | 6 |
| `07_event_keywords` | Keywords per event | Gemini 3.6 Flash | `halett/event-keyword-transcripts` | 6 |
| `08_transcript_keywords` | Keywords per video | Gemini 3.6 Flash | `halett/transcript-keyword-transcripts` | 3 |

`04_event_keyframes` datasets:

| Content | Slug | Pinned | Note |
|---|---|---|---|
| Images, part 1 | `thuyhalt/scenedetect-keyframes-folder-01-06` | 2 | private, not redistributed |
| Images, part 2 | `thuyhalt/scenedetect-keyframes-folder-07-12` | 2 | private, not redistributed |
| Images, part 3 | `thuyhalt/scenedetect-keyframes-folder-13-18` | 1 | private, not redistributed |
| Images, part 4 | `thuyhalt/scenedetect-keyframes-folder-19-26b` | 2 | private, not redistributed |
| Images, part 5 | `thuyhalt/scenedetect-keyframes-folder-26c-30` | 1 | private, not redistributed |
| Combined annotation | `halett/scenedetect-keyframes-annotation` | 2 | public |
| Per-video records | `halett/event-keyframe-transcripts` | 4 | public |

Auxiliary datasets:

| Dataset | Content | Slug | Pinned |
|---|---|---|---|
| `aux_map_keyframes` | Keyframe map CSVs from the organizers | private, not redistributed | 1 |
| `aux_whisper_metadata` | Aggregated Whisper metadata | `halett/metadata-whisper-transcripts` | 2 |
| `aux_map_video_topic` | Video to topic mapping | `thuyhalt/map-video-topic` | 1 |

Dataset URLs follow `https://www.kaggle.com/datasets/{slug}`. Use the pinned versions for reproducibility. Full details are in `dataset/manifest/dataset_metadata.json`.

**Keyframes.** 1,471 keyframe CSVs from the organizers are in scope. 1,439 match a video and 32 (in L25-a) have none. These CSVs are maps only. Keyframe images are produced by `04_event_keyframes`.

**Availability.** Source videos, keyframe images and the organizers' keyframe maps (`aux_map_keyframes`) are private and not redistributed. Obtain the videos and maps from the AIC organizers. Keyframe images can be regenerated with `04_extract_keyframes_by_event.ipynb`. See the `visibility` field in the manifest.

## Schema

### Final record (stage 08)

One record per video, keyed by `video_id` (for example `L01_V001`).

| Field | Type | Notes |
|---|---|---|
| `group_status` | string | `success` or `empty` |
| `correct_status` | string | `success` or `skipped` |
| `summary_status` | string | `success` or `skipped` |
| `transcript_summary_status` | string | `success` or `skipped` (news and empty videos) |
| `transcript_summary` | string or null | `""` for news, `null` for empty videos |
| `event_keywords_status` | string | `success` or `skipped` |
| `transcript_keywords_status` | string | `success` or `skipped` (news and empty videos) |
| `transcript_keywords` | list[string] | `[]` for news, **absent** for empty videos |
| `events` | list[event] | `[]` for empty videos |

Each event has `text`, `summary`, `summary_status`, `keywords` and `keywords_status`.

### Keyframe record (04_event_keyframes)

One JSON file per video (`videos-{group}-whisper/transcripts/{video_id}_transcript.json`), keyed by `video_id`. It keeps the stage 03 fields, including all tags, and adds:

| Field | Notes |
|---|---|
| `events[].keyframes` | Keyframes of each event |
| `video_keyframes` | Keyframes from a pass over the main duration, minus exact filename duplicates of event keyframes |
| `ads_frames`, `intro_outro_frames` | Copies of the events with those tags |
| `num_duplicate_keyframes_removed` | Number of duplicate entries removed |
| `keyframe_disk_check` | Comparison of the JSON with the saved images |

Each keyframe has `frame_ID`, `frame_idx`, `frame_path`, `video_ID`, `timestamp` and `time_in_seconds`. Images are stored as:

```
key_frame_folder_videos-{group}/keyframe_{video_id}/{video_id}_{frame_idx}_{time_in_seconds}.jpg
```

### Keyframe noise labels (05_keyframe_noise)

`combined_keyframes.json` keeps the keyframe fields and adds:

| Field | Type | Notes |
|---|---|---|
| `is_transition` | bool or `"unknown"` | `true` means the frame shows a transition effect |
| `type` | string | Raw model output. Every flagged frame has `fade/dissolve/wipe/blur_cut/none`, so it does not identify the transition type |
| `reason` | string | Short English reason from the model, or `unknown` |

To keep only clean frames, test `is_transition` against `false` explicitly. The string `"unknown"` is truthy.

```python
clean = [k for k in keyframes.values() if k["is_transition"] is False]
```

Keys in this file are renumbered and do not match the stage 04 keys. Join the two files on `frame_path`.

The dataset also includes `noise_report_by_group.csv` and `noise_report_by_group.json`. They group L26-a to L26-e as L26.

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

Use the same event order to attach the keyframes. `keyframe_record` is the value under `video_id` in the `04_event_keyframes` JSON.

```python
def attach_keyframes(final_events, keyframe_record):
    content = [e for e in keyframe_record["events"]
               if e.get("tag") not in ("intro/outro", "ads")]
    assert len(content) == len(final_events), "event count mismatch"
    return [{**f, "keyframes": k["keyframes"]}
            for f, k in zip(final_events, content)]
```

The organizers' keyframe CSVs are at:

```
map-keyframes-{source}/map-keyframes/{video_id}.csv    # source: aic23-b1, aic23-b2, aic25-b1
```

The extraction notebook uses their `pts_time` (seconds), `fps` and `frame_idx` columns. It computes `frame_idx = round(time * fps)` and checks the result against the CSV. The CSV values can be one frame lower than the rounded ones, apparently because of floating-point truncation.

| Column | Meaning |
|---|---|
| `n` | 1-based index of the keyframe within the video |
| `pts_time` | Timestamp in seconds |
| `fps` | Frame rate of the video |
| `frame_idx` | 0-based frame number, approximately `pts_time * fps` |


**Time base.** Checked with ffprobe on 1,438 videos (`L25_V029` is unreadable): video and audio streams both start at 0 and the nominal and average frame rates match, so event times and keyframe times share the same time base. The maximum error against the organizers' CSVs is 0.04 s (at most one frame). A visual spot check of 25 event starts in 5 videos showed no systematic offset.

## Build from scratch

An exact rebuild is not possible: stage 03 was revised by hand and LLM outputs can vary between runs. To reproduce the released data, download the pinned versions. The main steps of the pipeline are:

1. **Get the videos** from the AIC organizers (178.76 GB). The videos are not redistributed with this dataset. File names follow `{video_id}.mp4`.
2. **Transcribe (01)** with `01_whisper.ipynb`. Separate vocals with Demucs `mdx_extra`, then run faster-whisper with these settings:
   - `large-v3`, `language="vi"`, `compute_type="float16"`, `beam_size=5`, `temperature=0.0`
   - `word_timestamps=True`, `condition_on_previous_text=False`
   - `no_speech_threshold=0.6`, `log_prob_threshold=-1.0`, `compression_ratio_threshold=2.4`
   - VAD on: `min_silence_duration_ms=500`, `speech_pad_ms=200`
   - Drop segments with `no_speech_prob >= 0.6` or matching the like/share/subscribe regex, then number the segments.
3. **Group (02)** with `02_group_events.ipynb` and `dataset/prompts/02_group_events_{topic}.txt`. A result is accepted only if it covers every segment in order (up to 3 attempts).
4. **Revise (03).** Use the published dataset. Changes are listed in `change_report.xlsx`.
5. **Correct (04_corrected)** with `04_correct_events.ipynb`, in batches of 10 events (up to 3 attempts). `intro/outro` and `ads` events are dropped.
6. **Extract keyframes (04_event_keyframes)** with `04_extract_keyframes_by_event.ipynb`. List the groups and their input folders in `GROUPS`. The notebook writes one combined annotation per group; merging them into `combined_keyframes.json` is not included. This step can run in parallel with step 5.
7. **Label keyframe noise (05_keyframe_noise)** with `05_detect_keyframes_noise.ipynb`. Each run processes one group, split into 20 shards. The later cells (parsing and merging shards, labelling by `frame_path`, statistics) are illustrative only, because merging depends on how the shards were run.
8. **Summarize** with `05_summarize_events.ipynb` (one call per event, up to 3 attempts), then `06_summarize_transcripts.ipynb` (one call per non-news video, up to 5 attempts).
9. **Extract keywords** with `07_get_event_keywords.ipynb` (uses `dataset/prompts/07_get_event_keywords_{topic}.txt`), then `08_get_transcript_keywords.ipynb` (non-news videos only).

Stages `05_event_summarized` and 06–08 call the LLM only when `correct_status = success`. Set `VIDEO_TOPIC` to match each group; stages 06 and 08 skip news only when it is exactly `Tin tức thời sự`.

### About the notebooks

The notebooks in `dataset/pipeline/` are simplified versions of the code used to build the dataset. They show the method and main settings of each stage, not the original end-to-end scripts.

Because of the data size, processing on Kaggle was split by group, and the outputs were then combined and published as Kaggle datasets. Input paths, group settings and merge steps may need to be adapted before running. To use the data itself, download the pinned versions.

The LLM stages call Gemini 3.6 Flash through `kaggle_benchmarks`, using the free quota for verified Kaggle accounts (USD 10/day, USD 100/month at the time of building). To call the Gemini API or another provider instead, replace the `llm.prompt(...)` calls and the `@kbench.task` wrapper. The processing logic can stay the same. For stages 02 and 07, fill `build_prompt` with the matching file from `dataset/prompts/`.

### Recorded cost

| Stage | Hours | USD |
|---|---|---|
| 01 (GPU) | 85.3 | not recorded |
| 02 | 26.1* | 22.91 |
| 04_corrected | 20.1* | 53.64 |
| 04_event_keyframes (GPU) | 55.59 | not recorded |
| 05_event_summarized | 56.0* | 133.93 |
| 05_keyframe_noise (GPU) † | 968.85 | not recorded |
| 06 | 0.9 | 7.02 |
| 07 | 55.8* | 133.41 |
| 08 | 0.6 | 5.98 |
| **LLM total** | **159.5** | **356.89** |

\* Includes sleep between API calls, so it overstates processing time. Hours are cumulative, not wall-clock.

† **Stage 05_keyframe_noise is optional.** It was an experiment and no later stage depends on it. It took 968.85 GPU hours to flag 1.83% of frames (2.42% in news groups, under 1% elsewhere), and label accuracy has not been measured. The released labels are available for download, so there is no need to re-run it to use them. If you apply it to new data, consider running only the groups where transitions matter, or batching the inference (the notebook processes one image at a time).

## Known limitations

**Coverage**

- `L25_V029.mp4` is a broken file. It has no transcript and no extracted keyframes.
- 37 videos with a transcript file have no speech segments, so they have no events. Speech-only retrieval cannot find them or `L25_V029`.
- 32 keyframe CSVs in L25-a have no matching video.
- News (45.7%) and cooking (34.6%) dominate the dataset.

**Annotation quality**

- Transcripts may contain recognition errors, especially for names and numbers.
- Summaries and keywords are LLM-generated. Human verification is not documented.
- A `success` status means processing completed, not that the content is correct.
- Stage 04_corrected only logs a warning when the corrected/original length ratio falls outside 0.6–1.3.

**Keyframes**

- Only exact filename duplicates are removed, so near-identical frames can remain.
- `video_keyframes` can include ad frames. Only an `intro/outro` event at the very start or end is excluded from the main duration.
- `frame_ID` may have gaps, and may repeat if a frame fails to decode.
- Noise labels come from a single frame each and their accuracy has not been measured. In the current run, 5,944 of 325,453 frames are flagged (1.83%): 2.42% in news groups (L01–L22), 0.01% in L26 and 0.16–0.87% in the other groups.
- The `type` field cannot be used to filter by transition type. `reason` describes the effect in English and can serve as a rough reference; its accuracy has not been verified.