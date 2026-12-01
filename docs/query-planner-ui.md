# Query planner trong menu Search settings

Planner đã có trước đây được nối vào nhánh `feat/kairos-od-ocr`. Mở biểu tượng
ba thanh chỉnh ở góc trên bên phải, chọn tab **Planner**, bật **LLM planner**.
Tab **Search** vẫn giữ các lựa chọn OCR/OD có thể sửa thủ công.

## Luồng sử dụng

```mermaid
flowchart TD
    Q[Query tiếng Việt trong ô chính] --> M{Chế độ planner}
    M -->|Gemini API| A[Backend gọi Gemini một lần]
    A -->|Lỗi hoặc thiếu key| W[Gemini web: tạo prompt và copy/paste]
    M -->|Không dùng API| W
    A -->|Có kết quả| V[Kiểm tra schema, source_quote và route]
    W -->|Dán JSON| V
    V --> S[Chọn cảnh và route OCR/OD]
    S --> C[Apply plan: điền cấu hình tìm kiếm]
    C --> E[Người dùng xem/sửa ở tab Search]
    E --> R[Search: visual + OCR/OD local]
```

Plan chỉ phân tích yêu cầu, không trả lời câu hỏi hoặc tự chứng minh kết quả đúng.
Một request Analyze không tự chạy tìm kiếm, không retry provider âm thầm.
Nhánh manual dùng đúng schema/validator như API; backend không gọi Gemini trong
chế độ này. Người dùng tự dùng Gemini web và dán kết quả về.

## Cài đặt và chạy

```bash
uv sync --extra dev --extra planner
uv run python scripts/serve_ui.py --preview
```

`--preview` cho tạo/kiểm tra/áp dụng plan trong giao diện trước khi có index local.
Tìm kiếm vẫn cần nạp index thật như [hướng dẫn OD/OCR](od-ocr-integration.md).

Với môi trường đang có ở máy này:

```bash
cd /home/lequang/AIO_2026/multimedia-video-rag-kairos-od-ocr
PYTHONPATH=src ../multimedia-video-rag/.venv/bin/python scripts/serve_ui.py --preview
```

Để dùng API, tạo `.env` trong checkout này theo `.env.example`, đặt
`GEMINI_API_KEY` và restart server. Biến môi trường shell được ưu tiên hơn `.env`.
Không dùng key trong frontend và không đưa `.env` vào Git. Có thể đổi model bằng
`--planner-model <model-id>`; mặc định giữ model của planner cũ. Không gọi API lúc
khởi động. Không cần API key để chạy chế độ copy/paste.

## Không dùng API: Gemini web

1. Nhập mô tả vào ô query chính. Mở menu trên phải → **Planner** → bật công tắc.
2. Chọn **Gemini web · copy & paste**, chọn tác vụ KIS/QA/TRAKE tương ứng.
3. Bấm **Generate prompt**, **Copy prompt** rồi đưa prompt sang Gemini web.
4. Dán JSON trả về vào **Paste the plan from Gemini**, bấm **Validate plan**.
5. Xem thẻ kế hoạch: chọn cảnh, câu visual, một lựa chọn OCR và nhãn OD phù hợp.
6. Bấm **Apply plan**. Có thể sửa câu visual trước khi áp dụng; sau áp dụng có thể
   chỉnh OCR/OD ở tab Search. Bấm Search ở ô query chính để tìm.

Khi dùng planner, ô query chính giữ nguyên mô tả gốc để có thể chọn cảnh tiếp theo.
Câu English visual nằm trong thẻ kế hoạch, không ghi đè câu tiếng Việt người dùng.
Query hoặc tác vụ đổi thì plan cũ bị vô hiệu hóa; chọn cảnh/route khác cần Apply lại.

## Có API và xử lý lỗi

Chọn **Gemini API**, bấm **Analyze query**, sau đó review/apply như trên.
Nếu chưa có key, vẫn xem được lựa chọn API nhưng nút Analyze chưa bật; menu hướng
dẫn dùng `.env` hoặc chuyển sang Gemini web. Khi API trả 503/429/timeout hoặc
output chưa hợp lệ, giữ thông báo lỗi và dùng **Use Gemini web instead** để tạo
prompt cùng query. Không xuất plan giả hoặc kết quả tìm kiếm giả khi API lỗi.

## Phạm vi thực thi và các trường hợp cần review

- Plan có `visual_queries_en`, `criteria`, `routes`, `temporal_relations` và
  `ambiguities_vi`. Tiêu chí/quan hệ có `source_quote` để đối chiếu với query gốc.
  Validation kiểm tra cấu trúc và ràng buộc, không bảo đảm LLM hiểu đúng ngữ nghĩa.
- Adapter gom theo `criterion.scope`, mỗi lần áp dụng một cảnh. Không trộn OCR/OD
  của các cảnh trước/sau thành điều kiện xuất hiện trong cùng ảnh.
- Với một cảnh, ưu tiên câu whole visual duy nhất nếu có; với nhiều cảnh dùng
  các route visual của riêng cảnh. Thiếu câu visual thì phải điền trước khi tìm.
- Nhiều OCR query là các lựa chọn riêng, chọn một query mỗi lượt. Không nối các
  paraphrase/giả thuyết thành AND. OCR semantic không được tự đổi sang keyword.
- `od_labels` trong một route là các lựa chọn OR: người dùng chọn một nhãn. Nhiều
  route thay thế cho cùng criterion không tự bật cùng lúc. Nhãn không có trong
  evidence index thực tế không được tự áp dụng.
- Chỉ chuyển số lượng vật thể đơn giản như `2`, `>=2`, `hai` thành ngưỡng tối
  thiểu. Không tự biến phủ định, khoảng/giới hạn trên, số sự kiện hoặc đếm người
  có thuộc tính thành bộ lọc OD. Có cảnh báo/route cần review riêng.
- ASR, caption, audio event, verify/answer và quan hệ thời gian trong plan được
  giữ để review, chưa thực thi. Task QA không đồng nghĩa hệ thống đã sinh đáp án;
  task TRAKE chưa làm cho adapter tự xác minh thứ tự các bước từ plan.
- Mặc định áp dụng hybrid với `required=false`: bổ sung hạng, không tự hard-filter.
  Người dùng có thể chỉnh Search nhưng cần lưu ý lỗi OCR/OD gây mất kết quả.
- Backend lưu log plan trong `artifacts/planner`, gồm nguồn manual/API, model,
  query, plan, cảnh báo và lỗi an toàn. Kết quả search gắn `planner_ref`, query gốc,
  scope và câu visual thực sự đã dùng. Người dùng sửa cấu hình thì dữ liệu request
  thực tế được dùng; không gọi output planner là bằng chứng tìm được trong video.
- Cơ chế `v2-llm` cũ vẫn là tùy chọn tách câu visual thành các phần; nó khác với
  router đa nguồn này. Bật router không tự bật `v2-llm` hoặc gọi thêm API tách câu.

## Đoạn mô tả chức năng có thể dùng trong báo cáo

Hệ thống bổ sung một bước phân tích truy vấn bằng LLM để chuyển mô tả tiếng Việt
thành kế hoạch tìm kiếm có cấu trúc. Kế hoạch xác định các tiêu chí, cảnh và nguồn
thông tin đề xuất, gồm đặc trưng thị giác, chữ xuất hiện trong ảnh và nhãn đối
tượng. Người dùng có thể tạo kế hoạch bằng API hoặc đưa prompt sang Gemini web
và nhập lại kết quả JSON. Hai chế độ sử dụng chung cơ chế kiểm tra kế hoạch.
Trước khi tìm kiếm, người dùng chọn một cảnh và xem hoặc điều chỉnh cấu hình
visual/OCR/OD được đề xuất. Các yêu cầu chưa có bộ thực thi được ghi rõ để kiểm
tra tiếp. Thiết kế này hỗ trợ thao tác truy vấn và cho phép tiếp tục chuẩn bị
kế hoạch khi API gặp lỗi; tác động đến độ chính xác truy hồi cần được đánh giá
bằng thực nghiệm riêng.

## Kiểm chứng

Test dùng phản hồi provider được kiểm soát để kiểm tra success/503 và manual
fallback; không dùng API key thật, không gọi Gemini thật trong lượt kiểm tra.
Có test plan → controls → tìm kiếm trên fixture, kiểm tra sai quote, query/task
đổi, scope, OR alternatives, số lượng, module thiếu và HTTP cùng-origin.
Chưa có đánh giá chất lượng LLM routing/retrieval trên artifact thật.

Kết quả kiểm tra sau tích hợp: 38 test OD/OCR + planner đạt, gồm HTTP localhost;
toàn repo 430 passed, 4 skipped, 1 failed do file `hub-query-bank.txt` thiếu sẵn
ở nhánh gốc. Lint/format các file thay đổi và notebook checker đạt. Đã kiểm tra
handler JavaScript cho apply, chặn plan cũ, thông báo lỗi và chuyển manual;
chưa kiểm tra render bằng trình duyệt tự động. Web localhost đã trả HTTP 200 và
endpoint tạo prompt manual hoạt động. Không gọi Gemini thật trong lượt này.
