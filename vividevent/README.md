# ViVidEvent: a multi-genre Vietnamese video dataset with event-level transcripts and keyframes

`dataset_version 0.1` · `schema_version 0.2` · `benchmark_version 0.1`

> **Status: draft.** The data pipeline is documented. Queries are collected, ground truth is in progress, and evaluation is not implemented yet. Items marked **TODO** need confirmation.

## Overview

ViVidEvent is a Vietnamese video dataset in [`dataset/`](dataset/README.md), with a mini retrieval benchmark built on it in [`benchmark/`](benchmark/README.md). Each video's speech is transcribed, grouped into semantic **events**, corrected, summarized and tagged with keywords. It uses a subset of the videos from AI Challenge HCMC (AIC) 2023 and 2025.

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

## Contents

| Folder | What is in it |
|---|---|
| [`dataset/`](dataset/README.md) | Data layers, schema, pipeline, prompts, reports |
| [`benchmark/`](benchmark/README.md) | Queries, ground truth, evaluation protocol |

## Source & License

**Source.** Videos and keyframe maps come from the AIC organizers and are unmodified. Only part of the original AIC 2023 and AIC 2025 data is used.

| Source tag | Groups | Videos |
|---|---|---|
| `aic23-b1` | L01–L12 | 363 |
| `aic23-b2` | L13–L20 | 235 |
| `aic25-b1` | L21-a to L30-a | 841 |

**Rights.** The videos remain the property of their original broadcasters and producers. This project claims no ownership of them.

**License.**

- Code and prompts: Apache License 2.0.
- Annotations created for this project (transcripts, events, tags, summaries, keywords, keyframe records and noise labels): CC BY-NC-SA 4.0. This covers only our contribution and grants no rights to the underlying video content.
- Source videos, keyframe maps and keyframe images: not redistributed and not covered by the licenses above. Obtain the videos and maps from the AIC organizers.

## Citation / Acknowledgement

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