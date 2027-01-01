# Next step: Type 3 (Event Mention)

## Bản cũ
- Data transcript gồm các event, mỗi event chứa luôn chuỗi frame của nó.
- Khi build search, text và image bị nhập nhằng.
- Frame của các event đã được encode ở phần ảnh, nên việc mang theo và xử lý lại chúng ở phần transcript là thừa.

## Cần làm
- Tối ưu lại: phần transcript chỉ lo text, frame lấy từ phần ảnh.
- Dùng thêm `keywords` và `summary` của text.
- Cân nhắc thêm option tìm kiếm cho Type 3.

## Đề xuất (chưa chốt)
- Một bảng event duy nhất: `video_id`, `event_id`, `start`, `end`, `text`, `summary`, `keywords`.
- Frame của event tra theo `video_id` và khoảng `start`–`end` từ annotation tổng (`db_idx`), không lưu list keyframe trong metadata.
- Chunk và vector chỉ trỏ về số dòng của event.
- Option có thể có: tìm theo transcript, theo summary, theo keyword, hoặc kết hợp (merge bằng RRF).

## Câu hỏi cần quyết định
- `summary` có index riêng hay ghép chung với `text`? Index riêng tốn thêm RAM nhưng bật tắt được.
- `keywords` của dữ liệu dùng cho BM25, để lọc, hay để gợi ý từ khoá?
- Option mới là một type riêng hay là lựa chọn bên trong Type 3?
- So sánh với flow cũ bằng bộ query nào?

## Thứ tự thực hiện
1. Tối ưu cách encode và lưu cho 2 index (làm trước).
2. Nâng cấp khi transcript có thêm `keywords` và `summary`.

## Bước 1: hai index transcript

### Hiện trạng
- `FLATIP_DANGVANTUAN` và `BM25_FLATIP_DANGVANTUAN` cùng 78.006 chunk: 2 bộ vector, 3 bản metadata (kể cả `BM25_CHUNKS`).
- File JSON chép lại list `keyframes` của event cho từng chunk, nên tốn nhiều RAM.

### Việc cần làm
- [ ] So vector và metadata của hai bên. Nếu giống nhau thì giữ một index, bỏ `indexflatip.zip`.
- [ ] Lưu riêng: một file embedding, một bảng event, một bảng chunk (`event_row`, `text`).
- [ ] Không lưu `keyframes` theo chunk; frame tra từ annotation tổng.
- [ ] `bm25_index.pkl` chỉ lưu object `bm25`, đúng thứ tự với bảng chunk.
- [ ] Thử tách từ bằng `pyvi` trước khi encode dense. Model card của `dangvantuan/vietnamese-embedding` làm vậy, còn code hiện tại encode text thô. Nếu đổi thì phải áp dụng cho cả chunk lẫn query, rồi encode lại.
- [ ] Kiểm tra tỷ lệ chunk bị cắt do `max_seq_length=256`.
- [ ] Đảm bảo search trả đủ `k` event sau khi gộp chunk.
- [ ] Giữ một bộ query mẫu và kết quả cũ để so trước, sau.

## Bước 2: nâng cấp
- Code build hiện đã đọc `keywords` (dùng cho BM25 và vocab); `summary` chưa có.