# ViVidEvent → SceneSeek database

Cách tạo database của SceneSeek từ [ViVidEvent](../../vividevent/README.md) (`dataset_version 0.1`).
Phạm vi hiện tại: Frame Search, Event Boundary, Similar Frame. Phần transcript chưa chốt.

## 1. Đầu vào

| Nội dung | Kaggle slug | Version |
|---|---|---|
| Ảnh keyframe (5 phần) | `thuyhalt/scenedetect-keyframes-folder-*` (private) | 2, 2, 1, 2, 1 |
| Annotation gộp | `halett/scenedetect-keyframes-annotation` | 2 |
| Nhãn transition | `halett/noise-keyframe-annotation` | 2 |

## 2. Quy tắc của SceneSeek

- **Lọc frame:** bỏ frame bị gắn cờ transition: 325.453 − 5.944 = **319.509** frame. `[điền: frame "unknown" giữ hay bỏ]`
- **Ghép nhãn:** theo `frame_path`, không theo key (key của hai file khác nhau).
- **Nguồn frame:** `[điền: chỉ events[].keyframes hay cả video_keyframes; ads, intro/outro giữ hay bỏ]`
- **Ảnh hiển thị:** chuyển sang `.webp`, thư mục nhóm thêm hậu tố `_reduced`. `[điền: kích thước, chất lượng]`

## 3. Các bước

1. Lọc frame, đánh số lại key từ 0, xuất annotation.
2. Encode ảnh bằng `jinaai/jina-clip-v2` (1024 chiều) theo từng nhóm. `[điền: ảnh gốc hay ảnh đã giảm, dtype]`
3. Build FAISS `IndexHNSWFlat` (M = 32, efConstruction = 200, metric L2), add đúng thứ tự annotation.

## 4. Đầu ra

| File | Đặt tại | Key trong `config/databases.json` |
|---|---|---|
| Ảnh `.webp` | `static/images/key_frame_folder_reduced/` | `keyframes.folder_path` |
| `combined_keyframe_annotation.json` | cùng thư mục trên | `keyframes.annotation_path` |
| `merged_index_hnsw_jinaclipv2_v0.bin` | `static/databases/faiss-index-hnsw-jinaclipv2/` | `hnsw_jinaclipv2.index_path` |
| `image_info_dict.json` | cùng thư mục trên | `hnsw_jinaclipv2.info_path` |

`encoded_frames.pt` không còn cần, vì vector được lấy từ index.

## 5. Kiểm tra

- Số vector, số dòng annotation và số ảnh đều bằng 319.509.
- `frame_path` không trùng.
- Vector đã normalize (norm xấp xỉ 1).
- Dòng thứ `i` của index ứng với key `i` của annotation (thử Similar Frame ở nhiều nhóm).

## 6. Transcript (chưa chốt)

Xem `docs/TYPE3_NEXT_STEPS.md`.