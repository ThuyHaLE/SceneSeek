# ViVidEvent mini retrieval benchmark

`benchmark_version 0.1` · uses `dataset_version 0.1`

[Back to the project README](../README.md) · [Dataset](../dataset/README.md)

> **Status: draft.** Queries are collected, ground truth is in progress, and evaluation is not implemented yet.

## Video set

The benchmark runs on the 1,439 videos listed in [`video_list.txt`](video_list.txt), one `video_id` per line, without folder or extension. File paths are defined in the dataset metadata.

`L25_V029` is a broken file. It stays in the list so the video set matches the dataset.

News (45.7%) and cooking (34.6%) dominate, so read overall scores together with the per-topic scores.

## Queries & ground truth

**Queries are collected; ground truth is in progress.**

```
benchmark/
├── README.md
├── video_list.txt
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

## Evaluation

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

## Open decisions

- **TODO:** add an `unresolved` state for queries with no target found yet, and report its count with the scores.
- **TODO:** define Recall@k for queries with several targets (any target found, or share of targets found).
- **TODO:** define the submission row for event-level matching.