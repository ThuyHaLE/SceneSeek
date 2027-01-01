# SceneSeek

> Interactive video retrieval system — hỗ trợ 3 kiểu tìm kiếm (frame, chuỗi sự kiện theo thời gian, sự kiện được nhắc tới trong transcript) trên bộ dữ liệu 840 video (đa chủ đề: tin tức, thi đấu, dạy học, phim tài liệu...) của Hội thi AI Challenge HCMC 2026, kèm công cụ duyệt/xác nhận nhanh theo video.

> **Phiên bản:** bản hoàn thiện sau cuộc thi là [`2.0.1`](https://github.com/ThuyHaLE/SceneSeek/releases/tag/2.0.1). Nhánh `main` đang được dùng để phát triển tiếp (xem [Roadmap](#️-roadmap)).

<!-- TODO: thêm GIF demo. Link cũ trỏ tới SceneSeek-Demo-compressed.gif, file này không có trong repo. -->

## ✨ Features

**Retrieval**
- 🖼️ **Frame Search (Type 1)** — tìm 1 khoảnh khắc cụ thể bằng mô tả văn bản (text-image search), dùng Jina CLIP v2 + FAISS HNSW.
- ⏱️ **Event Boundary Search (Type 2)** — nhập 2–5 mô tả cảnh theo thứ tự thời gian, hệ thống tìm chuỗi frame khớp đúng thứ tự trong cùng 1 video. Hỗ trợ chế độ "tìm chính xác" (khớp đủ mọi cảnh) và "tìm tương đối" (cho phép thiếu 1 cảnh).
- 💬 **Event Mention Search (Type 3)** — tìm sự kiện được nhắc tới trong transcript video (text-text search), dùng model dangvantuan. Tự động chuyển sang hybrid search (dense + BM25, merge bằng Reciprocal Rank Fusion) khi có từ khoá. **Đây là type duy nhất hỗ trợ nhập keyword ở MVP này** — vì text-text dễ thiết kế keyword matching hơn text-image (Type 1/2).
- 🔗 **Similar Frame Search** — từ 1 frame trong kết quả, tìm các frame khác có nội dung tương tự (cosine similarity trên embedding đã encode sẵn, không cần encode lại).

**Query Assist**
- 🔤 **Keyword Suggestion** — gợi ý từ khoá cho ô tìm kiếm dựa trên rule-based extraction (n-gram + vocab, fallback bằng POS tagging tiếng Việt), có cache bằng SQLite theo query đã normalize. Thiết kế sẵn điểm mở rộng sang LLM-based sau này.

**Browse & Verify**
- 📂 **Data Browser** — duyệt keyframe theo video_ID + khoảng thời gian, dùng để xác nhận nhanh 1 chuỗi frame trước khi nộp kết quả.
- 📝 **Event Browser** — duyệt theo video_ID + khoảng event_id (local theo từng video), dùng để xác nhận nhanh cặp transcript–chuỗi frame trả về từ Type 3.

## 🏗️ Architecture Overview
![SceneSeek Architecture](diagram/SceneSeek_diagram.png)

<details>
<summary>Text version</summary>

<pre>
                     ┌───────────────────────────────┐
                     │        Frontend (React)       │
                     │  SearchContext / GalleryItem  │
                     └───────────────┬───────────────┘
                                     │ REST (fallback mock nếu 501/network error)
                     ┌───────────────▼────────────────┐
                     │      FastAPI routers           │
                     │  search_router / data_router   │
                     │        / event_router          │
                     └───────────────┬────────────────┘
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
 [Type 1: Frame]            [Type 2: Event Boundary]      [Type 3: Event Mention]
 Jina CLIP v2 (text)        Jina CLIP v2 (N queries)       dangvantuan (text-text)
 → HNSW index                → HNSW batch search           → FlatIP index
 → sort/group results        → cluster_by_video()          → optional hybrid: + BM25
                            (best_ordered_chain DP)        → RRF merge

        ┌─────────────────────────────────────────────────────────┐
        ▼                                                         ▼
 [Similar Frame]                                          [Browse & Verify]
 encoded_frames (preloaded)                          /api/data (by timestamp)
 → cosine similarity (torch.topk)                    /api/events (by event_id)
</pre>

</details>

Chi tiết thuật toán, schema, và các quyết định thiết kế xem tại [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 🛠️ Tech Stack

| Thành phần | Công nghệ |
|---|---|
| Text-image embedding (Type 1, 2) | Jina CLIP v2 (`jinaai/jina-clip-v2`) |
| Text-text embedding (Type 3) | dangvantuan (`dangvantuan/vietnamese-embedding`) |
| Keyword search (Type 3 hybrid) | BM25 (rank_bm25) + `pyvi` (tokenize tiếng Việt) |
| Vector index | FAISS — HNSW (Type 1/2), FlatIP (Type 3) |
| Keyword suggestion | Rule-based (n-gram + vocab) + `pyvi` POS tagging (fallback), cache bằng SQLite |
| Backend | Python + FastAPI (dependency injection qua `deps.py`) |
| Frontend | React (fetch-with-mock-fallback pattern) |

## 📦 Dataset

- **Nguồn**: 840 video do BTC cung cấp cho **AI Challenge HCMC 2026**. Video `L25_V029` bị hỏng nên không nằm trong database.
- **Nội dung**: tin tức thời sự, múa lân, dạy nấu ăn, ôn thi online, phim tài liệu ngắn...
- **Định dạng**: keyframe theo video (`video_ID`, `frame_ID`, `frame_idx`, `time_in_seconds`...) và transcript đã chia thành event. `event_id` được đánh số lại liên tục theo từng video khi khởi động (xem [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §2.4).
- **Cấu hình**: đường dẫn dữ liệu ở `config/databases.json`, tên model ở `config/models.json`.
- **Cách tạo database**: repo chưa kèm script tạo index từ video thô. Các file đã build sẵn được tải từ Google Drive (xem bên dưới).

[ViVidEvent](vividevent/README.md) là dataset được xây dựng sau cuộc thi, có chứa các video này (nhóm L21-a đến L30-a). SceneSeek `2.0.1` **không** dùng ViVidEvent.

## ⚙️ Yêu cầu hệ thống

- Windows 10/11, macOS hoặc Linux
- CPU tối thiểu 4 nhân (khuyến nghị 8+), không bắt buộc GPU
- RAM tối thiểu 8GB (khuyến nghị 16GB+)
- Ổ đĩa trống tối thiểu 12GB
- Python 3.9+, Node.js 18+
- Internet để tải database và model

## 🚀 Getting Started

> **Lưu ý:** hướng dẫn dưới đây dành cho bản `2.0.1`.
> Nhánh `main` đang chuyển sang database mới và Type 3 chưa hoàn thiện.
> 
### Cách 1: Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ThuyHaLE/SceneSeek/blob/2.0.1/app_notebook.ipynb)

1. Tạo tài khoản [ngrok](https://ngrok.com) và lấy **Authtoken**.
2. Trong Colab, mở 🔑 **Secrets**, thêm `NGROK_API_KEY` và bật **Notebook access**.
3. Chạy lần lượt các cell. Cell khởi động server in ra URL public; giữ cell đó chạy trong lúc dùng.

### Cách 2: Chạy local

**1. Cài đặt**

```bash
git clone --branch 2.0.1 https://github.com/ThuyHaLE/SceneSeek.git
cd SceneSeek
pip install -r requirements.txt
pip install sentence-transformers psutil gdown
```

**2. Tải dữ liệu** (chạy ở thư mục gốc của repo)

```bash
gdown 1djbpqHmyPDLe-a-9P4vQ8f498JjoWCIU   # key_frame_folder_reduced.zip
gdown 1KsC0QJ30kpq6OBTUwKOxj7OGOUgPjMfq   # encoded-frames.zip
gdown 1T2EmIsvPm4Ihyr0HxthnBQaLtDyWbiAD   # merged-index-hnsw-jinaclipv2-v0.zip
gdown 1WrgL7ohaMpL8c32xA6TXysZZS1vCBiTj   # combined_event_transcripts.zip
gdown 1DlwFzz3CwXTaUrqS73ILPLJmZcwKJWMx   # indexflatip.zip
gdown 12ARLXa2JoR3eUg3FrdrTeysfTWGC4L6S   # faiss-index-bm25_flatip-dangvantuan.zip

unzip -q key_frame_folder_reduced.zip -d static/images/key_frame_folder_reduced/
unzip -q encoded-frames.zip -d static/databases/jinaclipv2_encoded_frames/
unzip -q merged-index-hnsw-jinaclipv2-v0.zip -d static/databases/faiss-index-hnsw-jinaclipv2/
unzip -q combined_event_transcripts.zip -d static/databases/combined_event_transcripts/
unzip -q indexflatip.zip -d static/databases/faiss-index-flatip-dangvantuan/
unzip -q faiss-index-bm25_flatip-dangvantuan.zip -d static/databases/faiss-index-bm25_flatip-dangvantuan/
```

Trên Windows không có `unzip`, hãy giải nén thủ công vào đúng các thư mục trên.

**3. Build frontend và chạy**

```bash
cd sceneseek-frontend
npm install
npm run build
cd ..
uvicorn app:app --port 8000
```

Truy cập `http://localhost:8000`.

**Khi phát triển frontend:** chạy backend như trên, rồi mở terminal khác chạy `npm run dev` trong `sceneseek-frontend` (port `3000`, `/api` được proxy sang `8000`).

## 💡 Usage

1. Chọn loại tìm kiếm: **Frame** (Type 1), **Event Boundary** (Type 2), hoặc **Event Mention** (Type 3).
2. Với Type 2: nhập 2–5 mô tả cảnh theo đúng thứ tự thời gian mong muốn; chọn "tìm chính xác" hoặc "tìm tương đối".
3. Với Type 3: có thể thêm từ khoá để kích hoạt hybrid search (dense + BM25).
4. Trên kết quả, click 🔍 ở 1 frame để tìm các frame tương tự (Similar Frame Search).
5. Dùng **Data Browser** hoặc **Event Browser** để xác nhận lại chuỗi frame/transcript trước khi chốt kết quả cuối.

## ⚠️ Known Limitations

- **Refine chưa được implement ở backend.** Ba route `/api/search/{type}/refine` trả 501, frontend sẽ hiển thị kết quả giả lập bị xáo trộn. Đừng dựa vào kết quả của nút refine.
- Frontend cũng dùng mock data khi backend không chạy, nên có UI chưa có nghĩa là backend đã hoạt động.
- Like/dislike chỉ lưu trong bộ nhớ, mất khi restart server.
- `displayOption` không có tác dụng ở Type 2.
- Keyword suggestion chỉ dùng rule-based, giới hạn bởi độ phủ của `vocab`.
- Ô keyword chỉ có ở Type 3.

## 🗺️ Roadmap

Các mục dưới đây là kế hoạch, **chưa** được thực hiện.

- [ ] Bộ đánh giá cho cả 3 loại search (Recall@k, thời gian phản hồi)
- [ ] Baseline: `2.0.1` chạy trên dữ liệu ViVidEvent, giới hạn ở 840 video chung
- [ ] Cải tiến Type 3 với `text`, `summary`, `keywords` của ViVidEvent
- [ ] Lọc keyframe chuyển cảnh và keyframe gần trùng cho Type 1/2
- [ ] Implement refine ở backend
- [ ] Mở rộng lên toàn bộ ViVidEvent

## 📄 License / Acknowledgement

- **Code**: Apache License 2.0, xem [`LICENSE`](LICENSE).
- **Jina CLIP v2**: [CC BY-NC 4.0](https://huggingface.co/jinaai/jina-clip-v2), không dùng cho mục đích thương mại.
- **Vietnamese embedding**: [dangvantuan/vietnamese-embedding](https://huggingface.co/dangvantuan/vietnamese-embedding), xem license trên model card.
- **Dataset**: video do BTC AI Challenge HCMC cung cấp, không thuộc phạm vi license của repo này.