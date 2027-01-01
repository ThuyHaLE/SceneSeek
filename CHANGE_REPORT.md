# SceneSeek: Change Report

Ngày: 01/01/2027. So với: bản `2.0.1`.

## Bối cảnh dữ liệu

- Bản `2.0.1` chạy bình thường trên **database cũ**.
- Trên **database mới** (tạo từ ViVidEvent), `2.0.1` tràn RAM ngay khi setup.
- Database mới hiện chỉ cập nhật cho Type 1 và 2. Type 3 vẫn dùng file cũ (dự định điều chỉnh flow), nên setup Type 3 sẽ lệch với keyframe mới.

| File (`gdown` ID) | Nội dung | Cũ | Mới |
|---|---|---|---|
| Cũ `1djbpqHmyPDLe-a-9P4vQ8f498JjoWCIU`, mới `14hYWwvAAlFqvHFbCEI1WA_litDZeQxWv` | `key_frame_folder_reduced.zip` | 1,13 GB | 6,75 GB |
| Cũ `1KsC0QJ30kpq6OBTUwKOxj7OGOUgPjMfq`, mới `1QnJTxWzx_1LDXAYXYK0aIp0JyqadGaXz` | `encoded-frames.zip` (app không còn load) | 364,7 MB | 1,31 GB |
| Cũ `1T2EmIsvPm4Ihyr0HxthnBQaLtDyWbiAD`, mới `1nRmSE6LyR4CrvlCyB4IScH6P2Sp-fN3g` | `merged-index-hnsw-jinaclipv2-v0.zip` | 372,8 MB | 1,49 GB |
| `1WrgL7ohaMpL8c32xA6TXysZZS1vCBiTj` | `combined_event_transcripts.zip` | 4,3 MB | chưa đổi |
| `1DlwFzz3CwXTaUrqS73ILPLJmZcwKJWMx` | `indexflatip.zip` | 230,6 MB | chưa đổi |
| `12ARLXa2JoR3eUg3FrdrTeysfTWGC4L6S` | `faiss-index-bm25_flatip-dangvantuan.zip` | 227,7 MB | chưa đổi |

## 1. Tóm tắt

- Mục tiêu: chạy được trên bộ dữ liệu mới mà không tràn RAM (giới hạn 12 GB).
- Type 1, Type 2, Similar Frame: **chạy được trên dữ liệu mới**.
- Type 3: **chờ test**, phần dữ liệu transcript chưa cập nhật.

## 2. Thay đổi

### Load model
- jina-clip-v2 trên CPU load bằng `bfloat16` thay cho `float32` (model còn 1,73 GB).

### `config/databases.json`, `db_init.py`, `state.py`, `utils.py`

Bản cũ hard code đường dẫn trong cả `state.py` và `utils.py`. Bản mới khai báo một chỗ trong config:

```json
"keyframes": {
  "folder_path": "static/images/key_frame_folder_reduced",
  "annotation_path": "static/images/key_frame_folder_reduced/combined_keyframe_annotation.json"
}
```

- `database/db_init.py`: thêm `load_keyframes()` (đọc annotation) và `get_keyframe_folder()` (lấy `folder_path`).
- `state.py`: dùng hai hàm trên, xóa `_raw` sau khi dựng `ALL_FRAMES`.
- `utils.py`: thêm `reduced_path()` (`group/video/x.jpg` → `group_reduced/video/x.webp`); `build_thumbnail_url()` nhận thêm `folder_path`.

### `model_state.py`
- `HNSW_JINACLIPV2.info_dict` dùng chung `state.FRAME_BY_ID`.
  - Key đổi từ `str` sang `int`.
  - Tên field là `video_id`, `frame_id`, `timestamp_sec`.
- Kiểm tra số lượng và `frame_path` giữa index và annotation khi khởi động; lệch thì dừng.
- Bỏ load `encoded_frames`.
- Dựng lại `ALL_EVENTS`, `EVENT_INDEX`; bỏ biến `EVENT_TRANSCRIPTS`; cảnh báo keyframe không có trong annotation.

### `deps.py`
- Bỏ getter của `encoded_frames`.

### `tools/search_similar.py`
- Lấy vector bằng `index.reconstruct()` rồi tìm trên HNSW, thay cho quét cosine toàn bộ `encoded_frames`.
- `similarity = 1 - distance / 2`.
- Lưu ý: HNSW tìm gần đúng, kết quả có thể lệch nhẹ so với bản cũ.

### `tools/search_utils.py`
- `_enrich()` đổi tên field của `state` về tên gốc (`video_ID`, `frame_ID`, `time_in_seconds`).
- Tra `info_dict` bằng key `int`; bỏ bảng `_FRAME_PATH_TO_DB_IDX`.
- `_group_by_video()`:
  - Đổi L2 distance thành similarity trước khi tính điểm video (bản cũ trộn hai chiều xếp hạng ngược nhau).
  - Trọng số vị trí là `(k - position + 1) / k`.
  - `video_ranking_score` càng cao càng tốt.

### `routers/search_router.py`
- `/similar`: gọi `search_similar(row_idx)`, tra `info_dict` bằng key `int`.
- `/event-mention`: thêm `event_id` (id local theo video); khi hybrid thì `score` là điểm RRF.

## 3. RAM

| Thời điểm | RSS |
|---|---|
| `2.0.1` trên dữ liệu mới | vượt 12 GB |
| Sau khi đổi `bfloat16` | 9,98 GB |
| Sau khi sửa state và bỏ `encoded_frames` (khởi động) | 9,13 GB |
| Server đang phục vụ request | 8,64–8,98 GB |

## 4. Đã kiểm tra

- Vector trong HNSW khớp `encoded_frames` (cosine và norm xấp xỉ 1 tại 4 dòng mẫu).
- Test trên UI: Frame, Event Boundary, Similar Frame cho kết quả ổn.
- RAM không tăng dần qua các request đã thử.

## 5. Còn lại

- [ ] Cập nhật dữ liệu transcript và test Type 3 (dense và hybrid). Log hiện tại: 104 event bị bỏ, 1.792 keyframe không có trong annotation.
- [ ] Gộp dữ liệu transcript bị trùng (metadata, hai index FlatIP) để giảm RAM.
- [ ] Frontend: chỉ dùng mock khi chủ động bật.
- [ ] Cập nhật README: sơ đồ Similar Frame, link tải và bước giải nén `encoded-frames`, yêu cầu RAM (đang ghi tối thiểu 8 GB) và ổ đĩa (đang ghi 12 GB, dữ liệu mới lớn hơn nhiều).