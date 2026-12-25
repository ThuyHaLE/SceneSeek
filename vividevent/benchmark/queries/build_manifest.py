"""Quét benchmark/queries/ và tạo hoặc cập nhật manifest.csv.

Đường dẫn đang đặt cho Kaggle: đọc query từ dataset, ghi vào /kaggle/working.
"""
import csv
import re
from pathlib import Path

ROOT = Path("FrameFinderLE/vividevent/benchmark/queries")
MANIFEST = Path("FrameFinderLE/vividevent/benchmark/queries/manifest.csv")

OLD = MANIFEST if MANIFEST.exists() else ROOT / "manifest.csv"

MANUAL = ["status", "duplicate_of", "in_scope", "note"]
FIELDS = ["query_id", "year", "round", "type", "groups", *MANUAL]
NAME = re.compile(r"query-p([123])-(\d+)-(kis|qa|trake)\.txt")
FOLDERS = {  # mỗi năm BTC đặt tên folder một kiểu
    "2024": re.compile(r"pack(?P<round>[123])-group(?P<group>[A-Z])"),
    "2026": re.compile(r"SOTUYEN(?P<round>[123])-bo-de-thi"),
}

EXCLUDED = {  # query_id: (status, duplicate_of, note)
    "aic2026-p1-14-kis": ("duplicate", "aic2026-p1-8-kis", "BTC: trùng nội dung"),
    "aic2026-p2-27-qa": ("too_many_answers", "", "BTC: hơn 3 đáp án"),
    "aic2026-p3-5-qa": ("too_many_answers", "", "thông báo ghi p2-5"),
    "aic2026-p3-6-qa": ("too_many_answers", "", "thông báo ghi p2-6"),
    "aic2026-p3-9-kis": ("no_answer", "", "thông báo ghi p2-9"),
}


def load_old():
    if not OLD.exists():
        return {}
    with OLD.open(encoding="utf-8-sig", newline="") as f:
        return {row["query_id"]: row for row in csv.DictReader(f)}


def main():
    old = load_old()
    found = {}
    for path in sorted(ROOT.glob("aic*/*/*.txt")):
        year = path.parts[-3].removeprefix("aic")
        pattern = FOLDERS.get(year)
        folder = pattern.fullmatch(path.parts[-2]) if pattern else None
        name = NAME.fullmatch(path.name)
        if not folder or not name:
            print(f"Bỏ qua: {path.relative_to(ROOT)}")
            continue
        rnd = folder["round"]
        group = folder.groupdict().get("group", "")  # 2026 không tách bảng
        p, num, qtype = name.groups()
        query_id = f"aic{year}-p{rnd}-{num}-{qtype}"  # đợt lấy theo folder
        text = path.read_text(encoding="utf-8-sig").strip()

        item = found.setdefault(query_id, {"text": text, "groups": set(),
            "key": (int(year), int(rnd), int(num)), "row": {
                "query_id": query_id, "year": year, "round": rnd, "type": qtype,
                "status": "active", "duplicate_of": "", "in_scope": "", "note": ""}})
        if item["text"] != text:
            raise SystemExit(f"Cùng ID nhưng khác nội dung: {path.relative_to(ROOT)}")
        item["groups"].add(group)
        if p != rnd:
            item["row"]["note"] = f"tên file ghi p{p}"

    unknown = set(EXCLUDED) - set(found)
    if unknown:
        print(f"CẢNH BÁO, có trong EXCLUDED nhưng không thấy file: {sorted(unknown)}")
    missing = set(old) - set(found)
    if missing:
        raise SystemExit(f"Có trong manifest nhưng không thấy file: {sorted(missing)}")

    rows = []
    for query_id, item in sorted(found.items(), key=lambda kv: kv[1]["key"]):
        row = item["row"]
        row["groups"] = "".join(sorted(item["groups"]))
        row.update({k: v for k, v in old.get(query_id, {}).items() if k in MANUAL})
        if query_id in EXCLUDED:
            row.update(zip(["status", "duplicate_of", "note"], EXCLUDED[query_id]))
        rows.append(row)

    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Đã ghi {len(rows)} query vào {MANIFEST.name}")


if __name__ == "__main__":
    main()