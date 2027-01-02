# Changelog

Dự án bắt đầu với tên FrameFinderLE (1.x, từ AI Challenge HCMC 2024) và phát triển tiếp thành SceneSeek (2.x, AI Challenge HCMC 2026).

## [Unreleased]

### Added
- `database/build/`: notebook và README mô tả cách tạo database ảnh từ ViVidEvent.
- Cấu hình `keyframes` trong `config/databases.json`, cùng `load_keyframes()` và `get_keyframe_folder()`.

### Changed
- Database ảnh mới từ ViVidEvent (319.509 keyframe, đã lọc frame chuyển cảnh).
- jina-clip-v2 load bằng `bfloat16` trên CPU để giảm RAM.
- Similar Frame tìm trên FAISS HNSW thay vì quét `encoded_frames`.
- Metadata ảnh dùng chung với `state`, không giữ bản thứ hai.
- Kết quả Event Mention có thêm `event_id` (id local theo video).

### Fixed
- `group_by_videoid` xếp hạng sai do trộn L2 distance với trọng số vị trí.

### Removed
- Không còn load `encoded_frames.pt` khi khởi động.

### Known issues
- Type 3 vẫn dùng dữ liệu transcript cũ, chưa khớp keyframe mới.

Chi tiết: [`docs/CHANGE_REPORT.md`](docs/CHANGE_REPORT.md).

## [2.0.1] - 2026-12-31

Bản SceneSeek hoàn thiện sau [bản dự thi AI Challenge HCMC 2026](https://github.com/ThuyHaLE/SceneSeek/releases/tag/2.0.0): sửa các lỗi gặp phải khi thi, trong đó có lỗi làm hỏng UI, và chỉnh lại một số chỗ chưa ổn. Bản này không sử dụng ViVidEvent.

Xem [release 2.0.1](https://github.com/ThuyHaLE/SceneSeek/releases/tag/2.0.1).

## [2.0.0] - 2026-09-05

Bản dự thi AI Challenge HCMC 2026, bản đầu tiên mang tên SceneSeek.

Xem [release 2.0.0](https://github.com/ThuyHaLE/SceneSeek/releases/tag/2.0.0).

## [1.0.1] - 2025-05-17
### Added
- Weighted Exploration Adjustment: dynamically expands top-k based on score statistics to avoid local minima during refinement. Improves refinement robustness in low-confidence results.

Xem [release 1.0.1](https://github.com/ThuyHaLE/SceneSeek/releases/tag/1.0.1).

## [1.0.0] - (code freeze: 2024-09-29, documented 2025-04-30)
### Initial Release
- Stable release of FrameFinderLE with core features: CLIP integration, hashtag-based refinement, dual feedback systems, multi-modal search, and graph retrieval.
- Docs updated and finalized on 2025-04-30.

Xem [release 1.0.0](https://github.com/ThuyHaLE/SceneSeek/releases/tag/1.0.0).