from dataclasses import dataclass
from typing import Any, Dict
import logging, os
import psutil

import state
from models.model_init import load_model
from database.db_init import (
    load_jinaclipv2_encoded_frames, faiss_database_processing,
    load_bm25_flatip_dangvantuan, load_event_transcripts,
    load_keywords_resources, load_bm25_database,
)

logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_process = psutil.Process(os.getpid())
def _log_mem(label):
    logger.info(f"[MEM] after {label}: {_process.memory_info().rss / 1e9:.2f} GB")

@dataclass
class VectorDB:
    index: Any
    info_dict: Any  # HNSW: Dict[int, frame] (key = db_idx)

_log_mem("start")

# ---------- 1. jina-clip-v2 ----------
DEVICE, JINACLIPV2_MODEL = load_model(model_name='jina-clip-v2')
_log_mem("jina model")

_hnsw_index, _hnsw_info = faiss_database_processing("hnsw_jinaclipv2")
if not (_hnsw_index.ntotal == len(_hnsw_info) == len(state.FRAME_BY_ID) == len(state.FRAME_BY_PATH)):
    raise ValueError("Số frame của jina và annotation không khớp (hoặc frame_path bị trùng)")
for _row, _info in _hnsw_info.items():
    _frame = state.FRAME_BY_ID.get(int(_row))
    if _frame is None or _frame["frame_path"] != _info["frame_path"]:
        raise ValueError(f"Jina lệch annotation ở dòng {_row}")
del _hnsw_info

HNSW_JINACLIPV2 = VectorDB(index=_hnsw_index, info_dict=state.FRAME_BY_ID)
FRAME_PATH_TO_ROW: Dict[str, int] = {p: f["db_idx"] for p, f in state.FRAME_BY_PATH.items()}
_log_mem("hnsw")

JINACLIPV2_ENCODED_FRAMES = load_jinaclipv2_encoded_frames(DEVICE, database_name='jinaclipv2_encoded_frames')
if len(JINACLIPV2_ENCODED_FRAMES) != len(state.ALL_FRAMES):
    raise ValueError("encoded_frames lệch số dòng so với annotation")
_log_mem("encoded_frames")

# ---------- 2. Events ----------
_transcripts = load_event_transcripts(database_name='all_event_transcripts')

# TODO: chuẩn hóa rồi đưa events vào stage 
ALL_EVENTS: list = []
#sample: [0].keys() = ['video_id', 'event_id', 'source_event_id', 'start', 'end', 'text', 'frames', 'frame_count']
EVENT_INDEX: Dict[str, list] = {}
_skipped, _missing = 0, 0

for _event in sorted(_transcripts, key=lambda e: (e.get("video_id") or "", e.get("start") or 0)):
    _vid = _event.get("video_id")
    _kfs = _event.get("keyframes", [])
    _frames = [state.FRAME_BY_PATH[k["frame_path"]] for k in _kfs
               if k.get("frame_path") in state.FRAME_BY_PATH]
    _missing += len(_kfs) - len(_frames)
    if _vid is None or not _frames:
        _skipped += 1
        continue

    _events = EVENT_INDEX.setdefault(_vid, [])
    _item = {
        "video_id": _vid,
        "event_id": len(_events),  # đánh lại từ 0 cho mỗi video
        "source_event_id": _event.get("event_id"),
        "start": _event.get("start"),
        "end": _event.get("end"),
        "text": _event.get("text"),
        "frames": _frames,
        "frame_count": len(_frames),
    }
    _events.append(_item)
    ALL_EVENTS.append(_item)

logger.info("Events: %d, videos: %d, skipped: %d", len(ALL_EVENTS), len(EVENT_INDEX), _skipped)
if _missing:
    logger.warning("%d keyframe của event không có trong annotation", _missing)
del _transcripts, _event, _kfs
_log_mem("events")

# ---------- 3. Transcript search (sẽ làm lại) ----------
_DANGVANTUAN_DEVICE, DANGVANTUAN_MODEL = load_model(model_name='dangvantuan')
KEYWORDS_RESOURCES = load_keywords_resources(database_name='bm25_flatip_dangvantuan')
BM25, BM25_CHUNKS = load_bm25_database(database_name='bm25_flatip_dangvantuan')
FLATIP_DANGVANTUAN = VectorDB(*faiss_database_processing("flatip_dangvantuan"))
BM25_FLATIP_DANGVANTUAN = VectorDB(*load_bm25_flatip_dangvantuan(database_name='bm25_flatip_dangvantuan'))
_log_mem("all state")