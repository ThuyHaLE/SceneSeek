# ViVidEvent → SceneSeek database

Cách tạo database của SceneSeek từ [ViVidEvent](../../vividevent/README.md) (`dataset_version 0.1`).
Phạm vi hiện tại: Frame Search, Event Boundary, Similar Frame. Phần transcript chưa chốt.

## 1. Đầu vào

| Nội dung | Kaggle slug | Version |
|---|---|---|
| Ảnh keyframe (5 phần) | `thuyhalt/scenedetect-keyframes-folder-*` (private) | 2, 2, 1, 2, 1 |
| Annotation gộp | `halett/scenedetect-keyframes-annotation` | 2 |
| Nhãn transition (`combined_keyframes.json`) | `halett/noise-keyframe-annotation` | 2 |

Format của `combined_keyframes.json`:

```json
{
  "0": {
    "frame_ID": 0,
    "frame_idx": 284,
    "frame_path": "key_frame_folder_videos-l01/keyframe_L01_V001/L01_V001_284_11.38.jpg",
    "video_ID": "L01_V001",
    "timestamp": "0:00:11.380000",
    "time_in_seconds": 11.379999999999999,
    "is_transition": false,
    "type": "none",
    "reason": "No visible transition effect"
  }
}
```

Annotation đầu ra giữ 6 trường đầu; `is_transition`, `type`, `reason` được bỏ.

Cấu trúc ảnh gốc (mỗi dataset chứa một số thư mục nhóm):

```
scenedetect-keyframes-folder-01-06/key_frame_folder_videos-l01/keyframe_L01_V001/L01_V001_10012_400.5.jpg
scenedetect-keyframes-folder-26c-30/key_frame_folder_videos-l30-a/keyframe_L30_V001/L30_V001_1090_43.62.jpg
```

Tên nhóm lấy theo thư mục (`01`, `30-a`), không suy từ `video_ID`.

## 2. Quy tắc của SceneSeek

- **Lọc frame:** chỉ giữ frame có `is_transition == False`: 325.453 − 5.944 = **319.509** frame. Frame "unknown" (`is_transition` khác `True`/`False`) cũng bị bỏ.
- **Ghép nhãn:** theo `frame_path`, không theo key (key của hai file khác nhau).
- **Nguồn frame:** `[điền: chỉ events[].keyframes hay cả video_keyframes; ads, intro/outro giữ hay bỏ]`
- **Ảnh hiển thị:** resize còn 70% mỗi chiều (làm tròn xuống), lưu `.webp` quality 30, thư mục nhóm thêm hậu tố `_reduced`. Giữ cả ảnh transition để có thể dùng với annotation gốc hoặc annotation đã lọc.

## 3. Các bước

Chạy lần lượt các notebook `01_prepare_annotation`, `02_reduce_frames`, `03_encode_jinaclipv2`, `04_build_index` (bước 1–4 tương ứng). Đường dẫn và tham số nằm ở cell `CONFIG` của mỗi notebook.

1. Lọc frame, đánh số lại key từ 0, xuất `combined_keyframe_annotation.json` (các frame giữ lại) và `transition_keyframe_annotation.json` (các frame bị loại).
2. Giảm dung lượng ảnh theo từng nhóm.
3. Encode ảnh gốc (theo `frame_path`) bằng `jinaai/jina-clip-v2`, 1024 chiều. Model chạy `float16` trên GPU (`float32` trên CPU), vector được normalize và lưu `float32`. Có thể encode một lượt hoặc theo nhóm. Nếu theo nhóm, ghép đúng thứ tự annotation.
4. Build FAISS `IndexHNSWFlat` (M = 32, efConstruction = 200, efSearch = 128, metric L2), add đúng thứ tự annotation.

```mermaid
flowchart TD
    J[/"combined_keyframes.json"/]
    I[/"Ảnh keyframe gốc (.jpg)"/]

    J --> N1["01. Lọc annotation"]
    I --> N2["02. Reduce ảnh"]

    N1 --> A[/"combined_keyframe_annotation.json"/]
    N1 --> T[/"transition_keyframe_annotation.json"/]
    N2 --> W[/"Ảnh .webp (gồm cả transition)"/]

    A --> N3["03. Encode jina-clip-v2"]
    I --> N3
    N3 --> S[/"Shard .pt theo nhóm"/]

    S --> N4["04. Build FAISS HNSW"]
    A --> N4
    N4 --> B[/"merged_index_hnsw_jinaclipv2_v0.bin"/]
    N4 --> D[/"image_info_dict.json"/]
    N4 -. "không bắt buộc" .-> E[/"encoded_frames.pt"/]
```

## 4. Đầu ra

| File | Đặt tại | Key trong `config/databases.json` |
|---|---|---|
| Ảnh `.webp` | `static/images/key_frame_folder_reduced/` | `keyframes.folder_path` |
| `combined_keyframe_annotation.json` | cùng thư mục trên | `keyframes.annotation_path` |
| `merged_index_hnsw_jinaclipv2_v0.bin` | `static/databases/faiss-index-hnsw-jinaclipv2/` | `hnsw_jinaclipv2.index_path` |
| `image_info_dict.json` | cùng thư mục trên | `hnsw_jinaclipv2.info_path` |

`combined_keyframe_annotation.json` và `image_info_dict.json` chỉ chứa 319.509 frame đã lọc.

Dung lượng nén: ảnh (`key_frame_folder_reduced.zip`) 6,75 GB, index (`merged-index-hnsw-jinaclipv2-v0.zip`) 1,49 GB.

> **Ghi chú về `encoded_frames.pt` (zip 1,31 GB):** không còn bắt buộc, vì vector được lấy từ index; bỏ file này giúp giảm nguy cơ tràn RAM. Pipeline vẫn xuất nó: Similar Frame tìm bằng FAISS HNSW là tìm gần đúng, nên kết quả có thể hơi khác so với so sánh trực tiếp trên toàn bộ encoded frames. Nếu đủ RAM thì có thể cân nhắc giữ.

## 5. Kiểm tra

- Số vector và số dòng annotation đều bằng 319.509.
- Số ảnh `.webp` bằng 325.453 (gồm cả transition).
- Mọi `frame_path` trong annotation trỏ được tới ảnh hiển thị.
- `frame_path` không trùng.
- Vector đã normalize (norm xấp xỉ 1).
- Dòng thứ `i` của index ứng với key `i` của annotation (thử Similar Frame ở nhiều nhóm).

## 6. Transcript (chưa chốt)

Xem `docs/TYPE3_NEXT_STEPS.md`.