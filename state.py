# state.py

"""
Load & cache dataset once at process startup.

Code at top-level runs ONCE when the module is first imported
(Python caches the module in sys.modules) — whether imported from
app.py, deps.py, or any router, the JSON is only loaded once per process.

Note: if running multiple workers (uvicorn --workers N / gunicorn),
      each worker is a separate process → each worker will load its own JSON,
      RAM is not shared between workers (this is unrelated to file separation,
      the original combined app.py would behave the same way).
"""

import re
from typing import Any, Dict, List
from database.db_init import load_keyframes, get_keyframe_folder
from utils import build_thumbnail_url, parse_timestamp

# ---------------------------------------------------------------------------
# Load annotation (~320k items) — run once when module is imported
# ---------------------------------------------------------------------------

_FOLDER = get_keyframe_folder()
_raw = load_keyframes()
#sample {"0": {'frame_ID': 0, 'frame_idx': 284, 
# 'frame_path': 'key_frame_folder_videos-l01/keyframe_L01_V001/L01_V001_284_11.38.jpg', 
# 'video_ID': 'L01_V001', 'timestamp': '0:00:11.380000', 'time_in_seconds': 11.379999999999999}}

# Flatten into list with db_idx, normalize field names, pre-compute
# timestamp_sec and thumbnail URL at loading time → avoid transform repeat at each request.
#
# Format JSON:
#   { "frame_ID": int, "frame_idx": int, "frame_path": str,
#     "video_ID": str, "timestamp": str, "time_in_seconds": float }
ALL_FRAMES: List[dict] = []
for _k, _v in _raw.items():
    ALL_FRAMES.append({
        "db_idx":        int(_k),
        "video_id":      _v["video_ID"],
        "frame_id":      _v["frame_ID"],
        "frame_idx":     _v["frame_idx"],
        "frame_path":    _v["frame_path"],
        "timestamp":     _v["timestamp"],
        "thumbnail":     build_thumbnail_url(_v["frame_path"], _FOLDER),
        "timestamp_sec": _v.get("time_in_seconds", parse_timestamp(_v["timestamp"])),
    })

del _raw, _k, _v

# Lookup O(1) by db_idx / frame_path — use for similar-search
FRAME_BY_ID: Dict[int, dict] = {item["db_idx"]: item for item in ALL_FRAMES}
FRAME_BY_PATH: Dict[str, dict] = {item["frame_path"]: item for item in ALL_FRAMES}

# Index by video_id to filter O(1)
VIDEO_INDEX: Dict[str, List[dict]] = {}
for _item in ALL_FRAMES:
    VIDEO_INDEX.setdefault(_item["video_id"], []).append(_item)

# List of "L" (VD: "01", "21"...) to get directly from video_ID in data
_L_PREFIX_RE = re.compile(r"^L(\d+)_V")
_l_set = set()
for _vid in VIDEO_INDEX.keys():
    _m = _L_PREFIX_RE.match(_vid)
    if _m:
        _l_set.add(_m.group(1).zfill(2))
L_OPTIONS: List[str] = sorted(_l_set, key=lambda s: int(s))

# In-memory feedback store (loss when restart — note TODO in app.py: persist into DB when ready)    
FEEDBACK_STORE: Dict[str, Any] = {}