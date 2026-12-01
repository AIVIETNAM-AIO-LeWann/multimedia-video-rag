# Chạy demo hệ thống tìm khoảnh khắc

> Hệ thống tìm khoảnh khắc trong video chỉ bằng hai image embedding (SigLIP 2, BEiT-3). Kế hoạch
> xây dựng: [plans/system-build-plan.md](plans/system-build-plan.md). Mã thử nghiệm, chưa phải quyết
> định kiến trúc; tài liệu này chỉ nói cách chạy và kiểm tra.

## 1. Chuẩn bị một lần

```powershell
uv sync --extra dev --extra retrieval
$env:HF_TOKEN = "<token đọc các dataset aqpahm/aic2026-*>"
uv run python scripts/build_retrieval_index.py --output-dir indexes/dev
uv run python scripts/download_keyframes.py --workers 8      # ảnh để xem, ~51 GB
```

Chi tiết từng lệnh: [retrieval-experiments.md](retrieval-experiments.md) mục 1. Lần đầu chạy
`serve_ui.py` hoặc `smoke_demo.py`, vector trong index được giải nén và lưu vào
`artifacts/cache/<tên index>/` (~1,5 GB, vài phút); các lần sau chỉ mất khoảng 25 giây để nạp.

## 2. Làm nóng cache câu truy vấn (cần Colab, làm trước buổi demo)

Máy local không tải model nên câu chữ phải được encode trên Colab. Vector của mọi câu đã encode
được lưu vào `artifacts/cache/query-vectors.npz`; có file này thì demo chạy được **không cần Colab**.

1. Mở `notebooks/retrieval/query-encoder-server.ipynb` trên Colab (GPU), tải lên
   `indexes/dev/manifest.json`, Run all, chép `ENCODER_URL` và `ENCODER_KEY` (đổi mỗi phiên).
2. Viết các câu sẽ trình bày vào một file văn bản, mỗi dòng một câu (mẫu:
   `artifacts/demo/demo-queries.txt`; `artifacts/` không được commit). Nên xem thử từng câu trên UI
   trước để chắc kho video có kết quả.
3. Encode và kiểm tra:

```powershell
$env:ENCODER_KEY = "<key>"
uv run python scripts/smoke_demo.py --queries artifacts/demo/demo-queries.txt --encode --encoder-url <ENCODER_URL>
```

4. Kiểm tra lại **không có Colab** (đúng điều kiện lúc demo):

```powershell
uv run python scripts/smoke_demo.py --queries artifacts/demo/demo-queries.txt
```

5. (Nếu sẽ demo **tải ảnh lên**) kiểm tra server encode ảnh đúng như lúc ingest, khi Colab đang chạy
   notebook **bản hiện tại** (có `/encode_image`) và đã tải ảnh keyframe:

```powershell
uv run python scripts/check_image_encoder.py --encoder-url <ENCODER_URL>
```

   Script gửi 8 keyframe có sẵn qua `/encode_image` rồi so vector trả về với vector đã lưu trong index
   (cosine mỗi encoder phải ≥ 0,99; khoảng 0,999 là bình thường vì BEiT-3 chạy FP32 trên server còn
   index lưu từ model FP16). Thấp hơn nghĩa là cách xử lý ảnh trên server khác lúc ingest: **không dùng
   tính năng tải ảnh cho tới khi sửa**, vì kết quả sẽ sai mà không có báo lỗi.

`smoke_demo.py` chạy từng câu với `v2-parts`, `v2-full`, `v2-moment`, `rrf` và báo lỗi (thoát mã 1) nếu: không có
kết quả, trùng hàng, ranh giới khoảnh khắc sai (đầu > cuối, keyframe đại diện nằm ngoài, khác video),
một lượt tìm chậm hơn `--max-ms` (mặc định 3.000 ms), hoặc "tìm ảnh tương tự" lỗi. Script chỉ kiểm tra
hệ thống chạy được, **không đánh giá kết quả có đúng hay không**.

## 3. Chạy demo

Không có Colab (dùng cache):

```powershell
uv run python scripts/serve_ui.py --offline
```

Có Colab (câu mới được encode và tự lưu vào cache):

```powershell
$env:ENCODER_KEY = "<key>"
uv run python scripts/serve_ui.py --encoder-url <ENCODER_URL>
```

Mở `http://127.0.0.1:8800`. Khởi động mất khoảng 25 giây: bật server trước buổi demo. Huy hiệu ở góc
trên phải cho biết encoder: "Encoder trực tuyến" hoặc "Chỉ dùng bộ nhớ đệm · N câu".

## 4. Kịch bản trình bày gợi ý

1. **Câu một cảnh** (encoder "Cả hai"): kết quả là các khoảnh khắc; mỗi thẻ có ảnh, video, giờ và
   đầu–cuối của khoảnh khắc. Bấm một câu mẫu ở trang trống để bắt đầu nhanh.
2. **Câu nhiều cảnh** có ", then" ở mỗi chỗ chuyển cảnh: dòng trạng thái liệt kê các cảnh đã tách; thẻ
   ghi "khớp x/n cảnh". Mỗi cảnh nên là một câu đủ nghĩa, ít nhất 4 từ.
3. **Đổi encoder** (SigLIP 2 / BEiT-3 ở ô phân đoạn) và so danh sách kết quả: cho thấy hai model bổ sung nhau.
4. **PRF** (trong "Tuỳ chỉnh", chậm hơn khoảng gấp đôi): dòng thông tin dưới tiêu đề kết quả cho biết PRF
   có chạy không; PRF chỉ chạy khi kết quả đầu đủ chắc.
5. **Bấm một thẻ** (hoặc Enter): khung chi tiết với ảnh lớn, dải keyframe lân cận (viền xanh là keyframe đang
   xem, nền xanh nhạt là keyframe thuộc khoảnh khắc) và thông tin. Mũi tên trái/phải chuyển kết quả, Esc đóng.
6. **Tìm cảnh tương tự**: dùng keyframe đó làm truy vấn, không cần Colab; **Quay lại kết quả trước**
   trở về danh sách cũ.
7. **Tải ảnh lên** (nút, dán Ctrl+V, hoặc kéo thả ảnh vào trang): tìm khoảnh khắc giống một ảnh bất kỳ ngoài
   kho (JPEG, PNG, WebP, tối đa 8 MB). Cần Colab đang chạy; ảnh thu nhỏ hiện ở tiêu đề kết quả và
   **Quay lại** vẫn dùng được.
8. **Tinh chỉnh bằng ngôi sao:** ở kết quả của câu chữ, bấm ☆ trên vài thẻ đúng ý; thanh nổi ở đáy màn hình
   hiện "Tinh chỉnh theo N ảnh": kết quả được xếp lại theo độ giống với các ảnh đã chọn (và khác với phần
   còn lại của danh sách). Làm nhiều vòng được; "Quay lại" bỏ từng vòng. Không cần Colab với câu đã có
   trong cache.
9. **Tìm đoạn quanh mốc:** mở một thẻ, bấm "Tìm đoạn quanh mốc này": chạy lại câu truy vấn chỉ
   trong video đó, lấy keyframe đang xem làm mốc, trả về một khoảnh khắc chứa mốc (câu nhiều cảnh thì
   các cảnh được căn quanh mốc). Cách tìm mặc định "Đầy đủ" có thêm: độ tương phản của khoảnh khắc
   so với xung quanh, giới hạn 5 phút giữa hai cảnh, và ranh giới đầu–cuối được cắt sát hơn; chọn
   "Cơ bản" trong "Tuỳ chỉnh" để so với bản không có ba thứ đó.

## 5. Kiểm tra bằng tay trước buổi demo

- [ ] Mở trang: thấy ô mô tả, ô phân đoạn Encoder, nút Tuỳ chỉnh, Tải ảnh lên, Tìm, và các câu mẫu (khi đã có cache hoặc encoder).
- [ ] Câu một cảnh: lưới khoảnh khắc có đầu–cuối.
- [ ] Câu ba cảnh có ", then": trạng thái hiện các cảnh đã tách, thẻ có nhãn khớp x/n.
- [ ] Đổi Encoder sang "Chỉ BEiT-3": kết quả đổi.
- [ ] Bấm thẻ: khung chi tiết hiện đủ ảnh, dải keyframe (viền xanh đang xem, nền xanh nhạt thuộc khoảnh khắc) và nút hành động mà không phải cuộn; mũi tên trái/phải đổi kết quả.
- [ ] Tìm cảnh tương tự → lưới mới; Quay lại → lưới cũ.
- [ ] Gắn ☆ cho 2 thẻ, bấm "Tinh chỉnh theo 2 ảnh": danh sách đổi, hai thẻ đó vẫn ở gần đầu; Quay lại trả về danh sách cũ.
- [ ] Mở một thẻ, bấm "Tìm đoạn quanh mốc này": ra một thẻ trong cùng video, có đầu–cuối chứa mốc.
- [ ] Tìm một câu nhiều cảnh bằng "Đầy đủ" rồi bằng "Cơ bản" (Tuỳ chỉnh): đầu–cuối các thẻ của bản đầy đủ có thể hẹp hơn.
- [ ] Tải một ảnh lên (có Colab): ra lưới khoảnh khắc, trạng thái ghi tên ảnh; dán ảnh bằng Ctrl+V cũng chạy.
- [ ] Tải một file không phải ảnh: báo lỗi rõ, không gọi server.
- [ ] Tắt Colab, chạy `--offline`: câu đã cache vẫn chạy; câu mới hiện "Câu này chưa có trong bộ nhớ đệm" kèm nút Thử lại.
- [ ] Đặt chế độ tối của hệ điều hành: giao diện đổi theo, chữ vẫn đọc được.
- [ ] Mở ở chiều rộng điện thoại (hoặc thu nhỏ cửa sổ): không tràn ngang.

## 6. Xử lý sự cố

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `Lỗi: N queries are not in the query cache` | Câu chưa từng được encode | Chạy với `--encoder-url`, hoặc thêm câu vào file câu và chạy `smoke_demo.py --encode` |
| `Encoder server unreachable` / HTTP 502 | Colab ngắt hoặc tunnel đổi URL | Chạy lại notebook, dùng `--encoder-url` mới; hoặc `--offline` |
| `server uses revision ..., index images use ...` | Notebook encoder khác revision với index | Dùng đúng notebook trong repo, tải lên đúng `manifest.json` |
| `This encoder server cannot encode images` | Colab đang chạy bản notebook cũ, chưa có `/encode_image` | Chạy lại notebook hiện tại trong repo |
| `Searching by an uploaded image needs --encoder-url` | Đang chạy `--offline` | Chạy với `--encoder-url` (encode ảnh cần model) |
| Tải ảnh lên nhưng kết quả có vẻ lạ | Cách xử lý ảnh trên server lệch lúc ingest | Chạy `scripts/check_image_encoder.py` |
| Ô ảnh trống, "chưa tải ảnh Lxx_Vxxx" | Chưa tải `keyframes.tar` của video đó | `scripts/download_keyframes.py` |
| Khởi động lâu | Lần đầu giải nén vector từ FAISS | Chờ; lần sau dùng cache `.npy` |
| `Unknown method` / lỗi 400 khi tìm | UI và server không cùng phiên bản | Tải lại trang (Ctrl+F5) |
| Cache hỏng sau khi tắt máy giữa lúc ghi | Hiếm; file được ghi `.partial` rồi đổi tên | Xoá `artifacts/cache/query-vectors.npz` và encode lại |
| Đổi model/revision | Vector cũ không còn khớp index | `check_models` từ chối; xoá file cache và encode lại |

## 7. Giới hạn đã biết

- Bộ tách câu bằng luật chỉ cắt ở một số từ chỉ thời gian (", then", "Then", "Next", "Finally", "After"...);
  không thay đại từ ("he", "she") bằng danh từ. Câu không tách được sẽ được tìm như một cảnh.
- Cả hai encoder chỉ đọc 64 token đầu của câu; phần sau bị bỏ.
- "Đầy đủ" (`v2-full`, mặc định) dùng λ_c = 0,5 và cửa sổ 300 s chọn theo lập luận, **chưa chỉnh trên
  dữ liệu** và chưa được so với "Cơ bản" (`v2-parts`) bằng số liệu. Tinh chỉnh bằng ngôi sao chỉ chấm lại 5.000 keyframe tốt
  nhất của câu, nên một ảnh nằm ngoài nhóm đó không thể xuất hiện sau khi tinh chỉnh, và nó dùng câu đầy
  đủ, không dùng các cảnh đã tách. Tìm quanh mốc chỉ cho một khoảnh khắc trong một video.
- "Tìm ảnh tương tự" chỉ loại shot gốc, nên shot kề bên trong cùng video vẫn có thể xuất hiện.
- Tải ảnh lên cần server encoder (không dùng được `--offline`) và chỉ nhận một ảnh mỗi lần, tối đa 8 MB.
  Độ khớp với index chỉ được xác nhận khi bạn chạy `check_image_encoder.py` trên Colab thật.
- Kết quả của "ảnh tương tự" và của ảnh tải lên không gán nhãn được (không thuộc câu đánh giá nào).
- Chưa đo chất lượng tìm kiếm (R@k, MRR...) và không nằm trong phạm vi đồ án này.
- Thời gian tìm phụ thuộc máy. Trên máy phát triển, `smoke_demo.py` cho trung vị khoảng vài chục đến vài
  trăm ms mỗi lượt (chưa tính encode trên Colab); các lần đo khác nhau trong cùng ngày chênh nhau đáng
  kể, nên hãy tự chạy `smoke_demo.py` trên máy sẽ demo.

## Bố cục giao diện (2026-11-21, bản chat)

Giao diện tiếng Anh, tên **Kairos**, bố cục kiểu ChatGPT desktop, bảng màu theo Claude. **Dải biểu tượng** luôn hiện ở cột ngoài cùng: nút đóng/mở thanh bên (có vạch ngăn), Home (về New search), History (mở tìm trong lịch sử), Dataset (số video, keyframe, trạng thái encoder), Help (phím tắt), ảnh đại diện Admin. Menu Admin: Settings (số kết quả) và Appearance (đổi sáng/tối). Thanh bên: New search và lịch sử. Ô soạn: "+" tải ảnh lên và một nút mở bảng gộp **model** (Both encoders / SigLIP 2 / BEiT-3) với **mode** (thanh trượt 5 mức: Frames, Moments, Scenes, Full, Deep; Deep = Full + PRF). Admin là danh tính hiển thị, chưa có đăng nhập thật. Font Newsreader và DM Sans, gần với bộ chữ của Claude nhưng không phải chính nó.

## Đăng nhập

Trang cần đăng nhập: tài khoản `admin`, mật khẩu lấy từ `--admin-password` hoặc biến môi trường `KAIROS_ADMIN_PASSWORD`; nếu không đặt thì server tạo mật khẩu ngẫu nhiên và in ra khi khởi động. Phiên làm việc 12 giờ (cookie HttpOnly, SameSite=Strict, giữ trong bộ nhớ nên hết hiệu lực khi khởi động lại server), sai mật khẩu 5 lần thì khoá 30 giây. Mọi đường `/api/*` và `/img/*` trả 401 khi chưa đăng nhập; menu ảnh đại diện có Log out. Chỉ một tài khoản, mật khẩu giữ trong bộ nhớ (xem ghi chú trong `retrieval/auth.py`).
