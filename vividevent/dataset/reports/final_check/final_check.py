"""Cross-check output stage 01 đến 08.
Chạy trên Kaggle, add các dataset trong STAGES (đúng pinned_version trong metadata).
Kết quả: {OUTPUT}/status.csv, issues.csv
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("/kaggle/input/datasets") #folder containing dataset folders for stages 01-08
OUTPUT = Path("") #folder to save the output files, ex:benchmark/reports/final_check

STAGES = { 
    "01": "halett/collected-video-transcripts",
    "02": "halett/collected-event-transcripts",
    "03": "halett/revised-event-transcripts",
    "04": "thuyhalt/corrected-event-transcripts",
    "05": "thuyhalt/summarized-event-transcripts",
    "06": "halett/summarized-transcripts",
    "07": "halett/event-keyword-transcripts",
    "08": "halett/transcript-keyword-transcripts",
}
 
BASE_05 = {"text", "summary", "summary_status"}
BASE_07 = BASE_05 | {"keywords", "keywords_status"}
EVENT_KEYS = {
    "04": {"text_lst", "text", "correct_status"},
    "05": BASE_05, "06": BASE_05, "07": BASE_07, "08": BASE_07,
}
VIDEO_STATUS = {
    "02": ["status"],
    "03": ["status"],
    "04": ["group_status", "correct_status"],
}
VIDEO_STATUS["05"] = VIDEO_STATUS["04"] + ["summary_status"]
VIDEO_STATUS["06"] = VIDEO_STATUS["05"] + ["transcript_summary_status"]
VIDEO_STATUS["07"] = VIDEO_STATUS["06"] + ["event_keywords_status"]
VIDEO_STATUS["08"] = VIDEO_STATUS["07"] + ["transcript_keywords_status"]

counts = defaultdict(list)  # (stage, level, field, value) -> [video_id, ...]
issues = []                 # (stage, video_id, mô tả)


MAX_PRINT = 10  # số chỗ khác nhau được in cho mỗi stage; đặt None để in hết
printed = defaultdict(int)


def show_diff(video_id, where, old_stage, old, new_stage, new):
    """In giá trị cũ, mới và vị trí ký tự đầu tiên bị khác."""
    printed[new_stage] += 1
    if MAX_PRINT is not None and printed[new_stage] > MAX_PRINT:
        return
    a, b = str(old), str(new)
    pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    start = max(pos - 30, 0)
    print(f"\n{'=' * 70}\n{video_id} | {where} | khác từ ký tự {pos}")
    print(f"  quanh chỗ khác {old_stage}: {a[start:pos + 50]!r}")
    print(f"  quanh chỗ khác {new_stage}: {b[start:pos + 50]!r}")
    print(f"--- {old_stage} ({len(a)} ký tự):\n{a}")
    print(f"--- {new_stage} ({len(b)} ký tự):\n{b}")


def load_stage(stage):
    """Đọc toàn bộ record của một stage: {video_id: record}."""
    folder = ROOT / STAGES[stage]
    paths = sorted(set(folder.rglob("*_transcript.json"))
                   | set(folder.rglob("*_transcript_event.json")))
    records = {}
    for path in paths:
        video_id = path.name.split("_transcript")[0]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if video_id in records:
                issues.append((stage, video_id, "trùng file"))
            records[video_id] = data if stage == "01" else data[video_id]
        except Exception as e:
            issues.append((stage, video_id, f"lỗi đọc: {e!r}"))
    print(f"Stage {stage}: {len(records)} video ({folder})")
    return records


def content_events(info):
    return [e for e in info.get("events", []) if e.get("tag", "content") == "content"]


def check_status(stage, video_id, info):
    events = info.get("events", [])
    for field in VIDEO_STATUS[stage]:
        value = str(info.get(field, "missing"))
        counts[(stage, "video", field, value)].append(video_id)
        if value in ("missing", "failed", "partial"):
            issues.append((stage, video_id, f"{field}={value}"))
    for event in events:
        for field in ("correct_status", "summary_status", "keywords_status"):
            if field in event:
                counts[(stage, "event", field, str(event[field]))].append(video_id)


def check_segments(stage, video_id, info, whisper):
    """02, 03: seg_lst phải phủ đủ segment, đúng thứ tự."""
    if whisper is None or info.get("status") != "success":
        return
    expected = [s["id"] for s in whisper.get("segments", [])]
    actual = [i for e in info.get("events", []) for i in e.get("seg_lst", [])]
    if actual != expected:
        issues.append((stage, video_id, f"seg_lst lệch: {len(actual)} / {len(expected)} segment"))


def check_against_previous(stage, video_id, info, prev):
    events = info.get("events", [])

    if stage in EVENT_KEYS:
        wrong = sum(set(e) != EVENT_KEYS[stage] for e in events)
        if wrong:
            issues.append((stage, video_id, f"{wrong} event sai bộ field"))

    if prev is None:
        return

    if stage == "04":
        if info.get("group_status") != prev.get("status"):
            issues.append((stage, video_id, "group_status khác status của 03"))
        source = content_events(prev)
        if len(events) != len(source):
            total = len(prev.get("events", []))
            issues.append((stage, video_id,
                           f"{len(events)} event, 03 có {len(source)} content / {total} tổng"))
        elif any(a.get("text_lst") != b.get("text_lst") for a, b in zip(events, source)):
            issues.append((stage, video_id, "text_lst khác 03"))
        return

    # 05 đến 08: dữ liệu đã có ở stage trước phải được giữ nguyên
    old_stage = f"{int(stage) - 1:02d}"
    for key, value in prev.items():
        if key != "events" and info.get(key, "missing") != value:
            issues.append((stage, video_id, f"{key} bị đổi hoặc mất"))
            show_diff(video_id, key, old_stage, value, stage, info.get(key, "missing"))
    prev_events = prev.get("events", [])
    if len(events) != len(prev_events):
        issues.append((stage, video_id, f"số event {len(prev_events)} -> {len(events)}"))
        print(f"\n{video_id}: số event {old_stage}={len(prev_events)}, {stage}={len(events)}")
        return
    changed = set()
    for i, (new, old) in enumerate(zip(events, prev_events)):
        for k in sorted(set(new) & set(old)):
            if new[k] != old[k]:
                changed.add(k)
                show_diff(video_id, f"event {i}, {k}", old_stage, old[k], stage, new[k])
    if changed:
        issues.append((stage, video_id, f"event bị đổi field: {sorted(changed)}"))


def write_csv(name, header, rows):
    with open(OUTPUT / name, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    whisper = load_stage("01")
    all_ids = set(whisper)
    previous = {}

    for stage in list(STAGES)[1:]:
        records = load_stage(stage)
        for video_id in sorted(all_ids - set(records)):
            issues.append((stage, video_id, "thiếu file so với 01"))
        for video_id in sorted(set(records) - all_ids):
            issues.append((stage, video_id, "file không có ở 01"))

        for video_id, info in records.items():
            check_status(stage, video_id, info)
            if stage in ("02", "03"):
                check_segments(stage, video_id, info, whisper.get(video_id))
            else:
                check_against_previous(stage, video_id, info, previous.get(video_id))
        previous = records

    for vid, info in previous.items():
        s = info.get("transcript_summary", "missing")
        k = info.get("transcript_keywords", "missing")
        if info.get("correct_status") == "skipped":
            ok = s is None and k == "missing"
        elif int(vid[1:3]) <= 22:  # thời sự: L01-L22
            ok = s == "" and k == []
        else:
            ok = (isinstance(s, str) and s.strip() != ""
                  and isinstance(k, list) and len(k) > 0)
        if not ok:
            issues.append(("08", vid, "transcript_summary/keywords sai quy ước"))
            
    summary = []
    for key, ids in sorted(counts.items()):
        listed = "" if key[3] == "success" else " ".join(sorted(set(ids)))
        summary.append([*key, len(ids), listed])

    write_csv("status.csv", ["stage", "level", "field", "value", "count", "video_ids"], summary)
    write_csv("issues.csv", ["stage", "video_id", "issue"], issues)

    print(f"\nTổng số vấn đề: {len(issues)}")
    per_stage = defaultdict(int)
    for stage, _, _ in issues:
        per_stage[stage] += 1
    for stage, n in sorted(per_stage.items()):
        print(f"  Stage {stage}: {n}")


if __name__ == "__main__":
    main()