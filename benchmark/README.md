# ViVidEvent: a multi-genre Vietnamese video dataset with event-level transcripts and keyframes

`benchmark_version 0.1` · `schema_version 0.2`

> **Status: draft.** The data pipeline is documented. Queries are collected, ground truth is in progress, and evaluation (section 7) is not implemented yet. Items marked **TODO** need confirmation.

## 1. Overview

ViVidEvent is a mini benchmark for video retrieval in Vietnamese. Each video's speech is transcribed, grouped into semantic **events**, corrected, summarized and tagged with keywords. It uses a subset of the videos from AI Challenge HCMC (AIC) 2023 and 2025.

| Item | Count |
|---|---|
| Videos | 1,439 |
| Videos with a transcript | 1,438 |
| Videos with events | 1,401 |
| Events (content only) | 16,139 |
| Upload groups on Kaggle | 34 |
| Genres (topics) | 9 |
| Raw video size | 178.76 GB |

| Topic (label as stored) | English gloss | Prefix | Videos |
|---|---|---|---|
| Tin tức thời sự | News digest | L01–L22 | 658 |
| Món ngon mỗi ngày | Daily cooking show | L26 | 498 |
| Những điều nhỏ bé | "The little things" | L30 | 96 |
| Ôn thi tốt nghiệp Trung học phổ thông online | Online high-school exam revision | L25 | 56 |
| Hội thi múa lân | Lion dance competition | L24 | 43 |
| Giải đua xe đạp | Cycling race | L23 | 25 |
| Từ Mê Kông đến Cửu Long | "From the Mekong to the Cuu Long" | L28 | 24 |
| Xuôi dòng Mê Kông | "Down the Mekong" | L29 | 23 |
| Việt Nam đi là ghiền | Vietnam travel show | L27 | 16 |

Topic labels were assigned by humans from the video content (`thuyhalt/map-video-topic`).

## 2. Source & License

**Source.** Videos and keyframe maps come from the AIC organizers and are unmodified. Only part of the original AIC 2023 and AIC 2025 data is used.

| Source tag | Groups | Videos |
|---|---|---|
| `aic23-b1` | L01–L12 | 363 |
| `aic23-b2` | L13–L20 | 235 |
| `aic25-b1` | L21-a to L30-a | 841 |

**Rights.** The videos remain the property of their original broadcasters and producers. This project claims no ownership of them.

**License.**

- Source videos and keyframe maps: **TODO** (add the organizers' terms of use, and confirm that redistribution is allowed).
- Derived annotations (transcripts, events, summaries, keywords): **TODO** (choose a license compatible with the source terms).
- Code and prompts: **TODO**.

Until these are settled, no permission to reuse or redistribute should be assumed.

## 3. Data layers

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

Dataset URLs follow `https://www.kaggle.com/datasets/{slug}`. Use the pinned versions for reproducibility. Full details are in `benchmark_metadata_normalized.json`.

**Keyframes.** 1,471 keyframe CSVs are in scope. 1,439 match a video and 32 (in L25-a) have none. The layers above include keyframe maps, not keyframe images.

## 4. Schema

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

## 5. Build from scratch

An exact rebuild is not possible: stage 03 was revised by hand and LLM outputs can vary between runs. To reproduce the released data, download the pinned versions. To re-run the pipeline:

1. **Get the videos** from the per-group Kaggle datasets (178.76 GB).
2. **Transcribe (01).** Separate vocals with Demucs `mdx_extra`, then run faster-whisper with these settings:
   - `large-v3`, `language="vi"`, `compute_type="float16"`, `beam_size=5`, `temperature=0.0`
   - `word_timestamps=True`, `condition_on_previous_text=False`
   - `no_speech_threshold=0.6`, `log_prob_threshold=-1.0`, `compression_ratio_threshold=2.4`
   - VAD on: `min_silence_duration_ms=500`, `speech_pad_ms=200`
   - Drop segments with `no_speech_prob >= 0.6` or matching the like/share/subscribe regex, then number the segments.
3. **Group (02)** with `benchmark/prompts/02_group_events_{topic}.txt`. A result is accepted only if it covers every segment in order (up to 3 attempts).
4. **Revise (03).** Use the published dataset. Changes are listed in `change_report.xlsx`.
5. **Correct (04)** in batches of 10 events (up to 3 attempts). Drop `intro/outro` and `ads`.
6. **Summarize (05, 06).** One call per event (up to 3 attempts), then one per non-news video (up to 5 attempts).
7. **Extract keywords (07, 08).** Stage 07 uses `benchmark/prompts/07_get_event_keywords_{topic}.txt`. Stage 08 runs on non-news videos only.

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

## 6. Queries & ground truth

**Queries are collected; ground truth is in progress.**

```
benchmark/
├── queries/
│   ├── manifest.csv
│   ├── build_manifest.py
│   ├── aic2024/pack{1,2,3}-groupA/
│   └── aic2026/SOTUYEN{1,2,3}-bo-de-thi/
├── ground_truth/
│   ├── aic2024.jsonl
│   └── aic2026.jsonl
└── evaluation/
```

### Queries

The queries are the AIC preliminary-round queries from 2024 (group A) and 2026.

| Year | Round 1 / 2 / 3 | KIS | QA | TRAKE | Total | Active |
|---|---|---|---|---|---|---|
| 2024 | 25 / 30 / 35 | 75 | 15 | 0 | 90 | 90 |
| 2026 | 25 / 30 / 36 | 65 | 21 | 5 | 91 | 86 |

`manifest.csv` has one row per query: `query_id`, `year`, `round`, `type`, `groups`, `status`, `duplicate_of`, `in_scope`, `note`. Excluded queries are kept and marked:

| Query | `status` |
|---|---|
| `aic2026-p1-14-kis` | `duplicate` (of `aic2026-p1-8-kis`) |
| `aic2026-p2-27-qa`, `p3-5-qa`, `p3-6-qa` | `too_many_answers` |
| `aic2026-p3-9-kis` | `no_answer` |

The round in `query_id` comes from the folder name. The 2026 round 3 files are named `query-p2-*`.

**TODO:** confirm that the organizers allow the queries to be republished.

### Ground truth

One JSONL file per year, one line per annotated query. Positions are **frame IDs**. The values below only illustrate the format.

```json
{"query_id": "aic2026-p3-2-kis", "targets": [{"video_id": "L22_V026", "frames": [1505, 1782]}]}
{"query_id": "aic2026-p3-8-qa", "targets": [{"video_id": "L21_V018", "frames": [21160, 21403], "answers": ["SEGA"]}]}
{"query_id": "aic2026-p3-21-trake", "targets": [{"video_id": "L26_V156", "events": [[3328, 3328], [3799, 3799], [4850, 4850], [6710, 6710]]}]}
```

- `frames` is an inclusive `[first, last]` range.
- `targets` lists every correct video or separate segment.
- `answers` lists accepted forms of a QA answer.
- `events` has one range per TRAKE moment (E1, E2, ...), in order.

**Annotation rules**

- Verify every target by watching the video. Submission files only supply candidates.
- Pool candidates from several retrieval systems, not only the one being evaluated.
- Set `in_scope = yes` once a target is found, and `no` only if the video is certainly outside the dataset.

**TODO:** annotators, second-person check, annotation progress.

## 7. Evaluation

**Not yet implemented.** Proposed protocol, scored on `active` and `in_scope` queries.

**Submission format:** one CSV per query, no header, one candidate per row, best first.

| Type | Row |
|---|---|
| KIS | `video_id, frame_id` |
| QA | `video_id, frame_id, "answer"` |
| TRAKE | `video_id, frame_id_1, ..., frame_id_k` |

**Correctness**

| Level | A candidate is correct when |
|---|---|
| Frame (KIS) | the video matches and the frame is inside `frames` |
| Frame (QA) | the KIS rule holds and the answer is in `answers` |
| Frame (TRAKE) | the video matches and each frame is inside its `events` range |
| Event (KIS, QA retrieval only) | the video matches and the event overlaps `frames` |

Event times are in seconds: `frame = time × fps`, using the `fps` of that video from its keyframe CSV. Event-level matching is lenient for long events.

**Metrics:** Recall@1, @5, @10, @100 and MRR, reported per year, per query type and per topic. These are this benchmark's metrics, not the official AIC score.

**TODO:** evaluation script, partial credit for TRAKE, baseline results.

## 8. Known limitations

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

## 9. Citation / Acknowledgement

```bibtex
@misc{vividevent2026,
  title  = {ViVidEvent: A Multi-Genre Vietnamese Video Dataset
            with Event-Level Transcripts and Keyframes},
  author = {TODO},
  year   = {2026},
  note   = {Version 0.1},
  url    = {TODO}
}
```

**Acknowledgement.** We thank the organizers of AI Challenge HCMC 2023 and 2025 for the source videos and keyframe metadata, and the authors of Demucs, Whisper and faster-whisper. Event grouping, correction, summarization and keyword extraction used Google Gemini.