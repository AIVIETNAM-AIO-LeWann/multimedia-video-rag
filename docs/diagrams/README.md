# Sơ đồ trong README

Hai sơ đồ được tạo bằng [Archify](https://github.com/tt-a1i/archify) 3.3.2, đối chiếu mã nguồn `main` tại [`ad404f0`](https://github.com/AIVIETNAM-AIO-LeWann/multimedia-video-rag/tree/ad404f0e985388c36b73d5a339bb677ddbbd4451).

| Sơ đồ | Phạm vi | Nguồn chỉnh sửa |
|---|---|---|
| [Ingest](offline-ingestion-light.svg) | Phụ thuộc notebook; ASR từ video, các job trên ảnh từ keyframe | [JSON](offline-ingestion.json) |
| [Tìm kiếm visual](visual-search-light.svg) | Web trên `main`, encoder cloud hoặc query vector đã lưu, fusion và keyframe kết quả | [JSON](visual-search.json) |

Mỗi hình có bản `-light.svg` và `-dark.svg`; README chọn bằng `<picture>`. Các hình mô tả luồng, không khẳng định chất lượng model hoặc kết quả benchmark. OCR đang ở preflight/pilot theo tài liệu của revision được trích dẫn. Nhánh tích hợp Kairos được liên kết riêng trong README.

## Tái tạo

Với skill Archify đã cài, chạy từ thư mục gốc repository. Thay `/path/to/archify` bằng vị trí cài skill, chọn một `SLUG` trong hai giá trị `offline-ingestion` hoặc `visual-search`; type tương ứng là `dataflow` hoặc `architecture`.

Đặt `meta.output` trong JSON thành đường dẫn `OUTPUT.html` sẽ tạo, rồi dùng cùng đường dẫn đó trong lệnh dưới.

```bash
node /path/to/archify/bin/archify.mjs finalize TYPE \
  docs/diagrams/SLUG.json OUTPUT.html --repo-root . --quality showcase --json
node /path/to/archify/bin/export-svg.mjs OUTPUT.html NEW-light.svg light
node /path/to/archify/bin/export-svg.mjs OUTPUT.html NEW-dark.svg dark
```

Xuất ra tên mới, kiểm tra hình ở chiều rộng README rồi mới thay SVG đang dùng. Nguồn JSON ghim revision và có đường dẫn/dòng nguồn cho từng thành phần; khi code đổi, cập nhật các trích dẫn trước khi tạo lại. HTML tương tác và biên nhận kiểm tra được giữ trong thư mục làm việc `.archify/`, không cần để hiển thị SVG. Viewer dùng thanh công cụ tiếng Anh dự phòng; nhãn trên sơ đồ là tiếng Việt.
