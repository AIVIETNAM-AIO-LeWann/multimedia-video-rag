# Kịch bản thuyết trình bốn chương đầu trong khoảng 10 phút

**Đề tài:** Truy hồi khoảnh khắc video dựa trên mô tả ngôn ngữ tự nhiên  
**Sinh viên:** Phạm Anh Quốc — MSSV 2412939

## Hướng dẫn tập trình bày

Phần A là lời nói chính. Các khung công thức dành để chiếu trên slide, không đọc lần lượt từng ký hiệu. Phần B là tài liệu chuẩn bị cho câu hỏi phản biện, không tính vào 10 phút.

Mốc thời gian là dự kiến, có dành thời gian chỉ công thức và chuyển slide. Khi tập, ưu tiên nói rõ mục đích và ý nghĩa của phép tính. Kịch bản sử dụng phạm vi ngôn ngữ đang ghi trong báo cáo: truy vấn đưa vào bộ mã hóa là tiếng Anh; mô tả gốc tiếng Việt được chuyển ở bước chuẩn bị.

## A. Lời trình bày chính

### 0:00–0:20 | Mở đầu

Kính thưa quý thầy cô, em là Phạm Anh Quốc. Em xin trình bày đề tài “Truy hồi khoảnh khắc video dựa trên mô tả ngôn ngữ tự nhiên”. Hệ thống được xây dựng mang tên Kairos. Phần trình bày tập trung vào bài toán, cơ sở toán học, phương pháp giải quyết và cách hiện thực.

### 0:20–1:25 | Chương 1: Bài toán và phạm vi

Khi tìm kiếm trong một kho video lớn, người dùng thường nhớ nội dung nhưng không biết tên tệp hoặc thời điểm xuất hiện. Nhu cầu đặt ra là dùng một mô tả văn bản để tìm đúng video và xác định đoạn liên quan bên trong video đó.

Đầu ra của Kairos gồm video, khoảng thời gian ước lượng và ảnh đại diện để kiểm tra. Dữ liệu sử dụng là kho AIC 2026 với 873 video, khoảng 130 giờ và hơn 335 nghìn khung hình đại diện.

Đề tài tập trung vào ba vấn đề: đối sánh mô tả với hình ảnh, tổ chức các kết quả rời rạc thành đoạn thời gian và hỗ trợ người dùng tinh chỉnh qua nhiều lượt. Hai nguồn đặc trưng được sử dụng là SigLIP 2 và BEiT-3 với trọng số có sẵn, không huấn luyện lại.

Trong bản hiện thực, truy vấn được xử lý bằng tiếng Anh; mô tả gốc tiếng Việt được chuyển ở bước chuẩn bị. Phạm vi truy hồi dựa trên nội dung ảnh, không bổ sung nhận dạng tiếng nói, nhận dạng chữ hay mô tả ảnh tự động.

### 1:25–3:10 | Chương 2: Biểu diễn và đối sánh

Trước hết, em phân biệt cảnh quay với khoảnh khắc cần tìm. Cảnh quay là chuỗi hình liên tục giữa hai lần chuyển cảnh; còn khoảnh khắc là khoảng thời gian đáp ứng mô tả, có thể trải qua nhiều cảnh. Khung hình đại diện là ảnh được lấy mẫu để phục vụ đối sánh.

Với mỗi mô hình, ảnh và văn bản được chuyển thành vectơ đặc trưng. SigLIP 2 học cách phân biệt cặp ảnh và mô tả tương ứng thông qua hàm mất mát sigmoid. BEiT-3 học dự đoán các phần thông tin bị che, sau đó được tinh chỉnh cho truy hồi bằng mục tiêu tương phản. Đồ án sử dụng các trọng số đã học này để tạo vectơ.

Về mặt toán học, gọi x là vectơ ảnh và z là vectơ văn bản của cùng một mô hình. Mỗi vectơ được chia cho chuẩn L hai để có độ dài bằng một. Khi đó, độ tương đồng cosine chính là tích vô hướng, được tính bằng tổng các tích tọa độ tương ứng.

**Công thức trên slide — không đọc từng chỉ số:**

$$
\widehat{\mathbf x}=\frac{\mathbf x}{\|\mathbf x\|_2},\qquad
\widehat{\mathbf z}=\frac{\mathbf z}{\|\mathbf z\|_2},\qquad
s=\widehat{\mathbf x}^{\top}\widehat{\mathbf z}.
$$

Điểm nằm trong khoảng từ âm một đến một. Giá trị lớn hơn thể hiện hai hướng gần nhau hơn trong không gian mô hình đã học; đây không phải xác suất nội dung đúng. Chuẩn hóa độ dài giúp phép so sánh tập trung vào hướng của vectơ.

SigLIP 2 và BEiT-3 có hai không gian riêng, nên từng cặp ảnh và văn bản phải được đối sánh trong đúng mô hình tương ứng. Việc phối hợp hai nguồn được thực hiện trên điểm số. Đây là cơ sở cho phương pháp ở chương tiếp theo.

### 3:10–4:00 | Chương 3: Chuẩn bị dữ liệu

Quá trình chuẩn bị bắt đầu bằng phân chia cảnh quay với TransNetV2, lấy ảnh theo độ dài cảnh và giảm các khung quá tương tự. Mỗi ảnh được mã hóa thành hai vectơ: SigLIP 2 có 1152 chiều, BEiT-3 có 1024 chiều.

Hai nguồn được đồng bộ theo định danh khung hình để cùng một hàng luôn trỏ đến đúng ảnh, video và thời điểm. Các vectơ đơn vị được xếp thành ma trận và lưu trước khi tìm kiếm.

Khi có truy vấn mới, phép nhân ma trận đặc trưng với vectơ văn bản cho điểm của toàn bộ ảnh. Nhờ vậy, mỗi lượt tìm không cần mã hóa lại kho video.

### 4:00–5:15 | Chương 3: Chuẩn hóa và kết hợp điểm

Hai mô hình có thể cho phân bố điểm khác nhau. Vì vậy, em chuẩn hóa riêng từng nguồn bằng cách trừ trung bình rồi chia cho độ lệch chuẩn trên toàn kho, đối với chính truy vấn đang xét.

**Công thức trên slide — S chỉ SigLIP 2, B chỉ BEiT-3:**

$$
\begin{aligned}
z_i^{(e)}&=\frac{s_i^{(e)}-\mu_e}{\max\{\sigma_e,\varepsilon\}},\quad e\in\{S,B\},\\
F_i&=wz_i^{(S)}+(1-w)z_i^{(B)},\\
E_i&=\frac{F_i-\mu_F}{\max\{\sigma_F,\varepsilon\}}.
\end{aligned}
$$

Giá trị sau chuẩn hóa cho biết một ảnh có điểm cao hay thấp so với mặt bằng của mô hình đó. Hai dãy được cộng với trọng số w và một trừ w. Giá trị mặc định w bằng không phẩy năm, tương ứng với đóng góp bằng nhau sau chuẩn hóa.

Phép cộng làm thay đổi độ phân tán, tùy vào trọng số và mức tương quan giữa hai nguồn. Do đó, kết quả được chuẩn hóa thêm một lần để các ngưỡng xử lý tiếp theo sử dụng cùng dạng thang đo.

Ở đây, chuẩn hóa không chứng minh điểm có phân bố chuẩn; trọng số bằng nhau cũng chưa phải một lựa chọn tối ưu đã được xác nhận. Hai vấn đề này cần được phân biệt với tính đúng của phép tính.

### 5:15–7:40 | Chương 3: Tạo khoảnh khắc và xử lý thứ tự

Từ điểm ảnh, em lấy giá trị lớn nhất trong một cảnh làm điểm cảnh. Cách này giữ được dấu hiệu nổi bật khi nó chỉ xuất hiện ở một vài vị trí.

Các cảnh liên tiếp vượt ngưỡng tham chiếu được ghép thành khoảnh khắc ứng viên trong cùng video. Ngưỡng phụ thuộc số cảnh vì video dài có nhiều cơ hội xuất hiện điểm cao ngẫu nhiên hơn. Cách xác định ngưỡng dựa trên một xấp xỉ thống kê; mức phù hợp với dữ liệu thực tế vẫn cần được kiểm chứng.

Với truy vấn nhiều diễn biến, câu được biểu diễn bằng mô tả tổng thể và các phần theo thứ tự. Bài toán là chọn cảnh phù hợp cho từng phần, đồng thời kiểm soát khoảng cách thời gian giữa chúng.

**Công thức trên slide — điểm của một phương án gán:**

$$
C_h(q_j)=\max_{i\in\mathcal I_h}E_i(q_j),\qquad
g_j(h)=C_h(q_j)-\tau_v,
$$

$$
A(\pi)=\sum_{r=1}^{R}g_{j_r}(h_r)
-\lambda\sum_{r=2}^{R}\bigl(t_{h_r}-t_{h_{r-1}}\bigr).
$$

Trong công thức, điểm gán một phần vào một cảnh là điểm cảnh trừ ngưỡng của video. Tổng điểm của phương án cộng các giá trị này rồi trừ mức phạt khoảng cách. Hệ số lambda quy định chi phí cho mỗi giây cách biệt; cửa sổ W giới hạn khoảng cách giữa hai phần được gán liên tiếp.

Phương án tốt nhất được tìm bằng quy hoạch động. Ở mỗi bước, thuật toán xét hai lựa chọn: bỏ qua phần hiện tại, hoặc gán nó vào một cảnh và nối với kết quả tốt nhất trước đó. Các kết quả trung gian được lưu để tránh tính lặp; đường truy vết cho biết những phần đã được gán vào các cảnh nào.

Thứ tự cảnh là không giảm, nghĩa là hai phần có thể cùng thuộc một cảnh. Việc cho phép bỏ qua cũng có thể tạo kết quả chỉ khớp một phần mô tả, nên thông tin gán được giữ để người dùng kiểm tra.

Sau đó, ảnh có điểm mô tả tổng thể cao nhất được chọn làm đại diện. Hai mốc thời gian được xác định trong cảnh đầu và cảnh cuối; khi bật tinh chỉnh, chúng được điều chỉnh theo mức tăng và giảm điểm. Các ứng viên được giảm trùng lặp rồi xếp hạng. Độ chính xác ranh giới vẫn bị giới hạn bởi các ảnh đã lấy mẫu.

### 7:40–9:35 | Chương 4: Thiết kế và hiện thực

Kairos được tổ chức thành ba khối. Trình duyệt nhận yêu cầu và hiển thị kết quả. Máy chủ cục bộ giữ dữ liệu, xác thực truy cập và thực hiện truy hồi. Dịch vụ trên GPU từ xa mã hóa những văn bản hoặc ảnh đầu vào mới.

Đặc trưng được lưu bằng FAISS và nạp thành ma trận để tính điểm. Thông tin video, cảnh quay, thời điểm và đường dẫn ảnh được lưu trong SQLite. Tệp kê khai ghi nhận phiên bản dữ liệu và mô hình để đối chiếu tính tương thích.

Trước khi sử dụng vectơ trả về, máy chủ kiểm tra phiên bản, số chiều và điều kiện chuẩn hóa. Vectơ truy vấn được lưu trong bộ nhớ đệm cục bộ; những câu đã có đủ dữ liệu hợp lệ có thể tìm lại mà không gọi dịch vụ mã hóa. Đầu vào mới vẫn cần kết nối.

Giao diện cho phép chọn mô hình, chế độ tìm kiếm và mở từng kết quả để xem ảnh lớn cùng các khung hình lân cận. Ba thao tác tinh chỉnh gồm tìm tương tự từ ảnh, tìm quanh mốc đã chọn và điều chỉnh danh sách theo các ảnh được đánh dấu phù hợp.

Tìm tương tự hỗ trợ khám phá nội dung gần nhau về thị giác. Chọn mốc thu hẹp việc tìm vào video chứa ảnh đó. Phản hồi trực tiếp sử dụng lựa chọn của người dùng trong danh sách đã xem để chấm lại kết quả.

Các chức năng đăng nhập, thông báo lỗi và quay lại lượt trước giúp duy trì quá trình làm việc nhiều bước. Bản triển khai phục vụ sử dụng cục bộ, với cấu hình được ghi nhận để có thể kiểm tra và tái lập.

### 9:35–10:00 | Kết thúc

Qua bốn chương đầu, đồ án đã xây dựng một quy trình từ biểu diễn ảnh và văn bản đến xác định khoảnh khắc, rồi tích hợp thành hệ thống Kairos có tương tác.

Đóng góp tập trung vào tổ chức dữ liệu, phương pháp xử lý và hiện thực hệ thống. Mức cải thiện chất lượng truy hồi cần được xác nhận riêng trên tập có nhãn.

Em xin kết thúc phần trình bày và kính mong nhận được ý kiến từ quý thầy cô.

## B. Chuẩn bị cho câu hỏi về toán

Phần này dùng để hiểu và trả lời sâu hơn, không đọc thêm vào lời trình bày chính. Các ký hiệu được giữ gần với báo cáo; trong công thức chuẩn hóa, $z_i^{(e)}$ là điểm chuẩn hóa, khác vectơ văn bản $\mathbf z$ ở phần cosine.

### 1. Vì sao cosine nằm trong khoảng từ −1 đến 1?

Theo bất đẳng thức Cauchy–Schwarz:

$$
|\mathbf x^\top\mathbf z|\leq\|\mathbf x\|_2\|\mathbf z\|_2.
$$

Chia hai vế cho tích chuẩn của hai vectơ khác không sẽ có giới hạn của cosine. Khi đã chuẩn hóa độ dài, khoảng cách Euclid bình phương còn thỏa

$$
\|\widehat{\mathbf x}-\widehat{\mathbf z}\|_2^2=2-2s.
$$

Vì vậy, trên cùng tập vectơ đơn vị, xếp hạng cosine giảm dần tương đương xếp hạng khoảng cách Euclid tăng dần trong phép tính chính xác.

### 2. SigLIP 2 và BEiT-3 học như thế nào?

**SigLIP 2 — thành phần đối sánh theo cặp:** với $y_{ij}=1$ cho cặp tương ứng và $y_{ij}=0$ cho mẫu âm,

$$
p_{ij}=\sigma(\alpha s_{ij}+b),\qquad
\ell_{ij}=-y_{ij}\log p_{ij}-(1-y_{ij})\log(1-p_{ij}).
$$

Ở đây, $\sigma(u)=1/(1+e^{-u})$, $\alpha>0$ điều chỉnh thang điểm và $b$ là độ lệch. Giảm mất mát khuyến khích tăng điểm cặp tương ứng và giảm điểm mẫu âm. SigLIP 2 còn có các mục tiêu học bổ sung; biểu thức này mô tả thành phần đối sánh.

**BEiT-3 — tiền huấn luyện dự đoán token bị che:**

$$
\mathcal L_{\mathrm{mask}}=-\frac{1}{|\mathcal M|}
\sum_{k\in\mathcal M}\log p_\theta(u_k\mid\widetilde u).
$$

$\mathcal M$ là tập vị trí cần dự đoán, $u_k$ là token mục tiêu và $\widetilde u$ là đầu vào sau khi che. Với ảnh, mục tiêu là mã thị giác rời rạc. Khi tinh chỉnh truy hồi, một thành phần mất mát tương phản theo chiều ảnh sang văn bản có dạng

$$
\ell_i^{I\rightarrow T}=-\log
\frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{B}\exp(s_{ij}/\tau)},\qquad \tau>0.
$$

Mẫu số xét các mô tả trong lô $B$ cặp; chiều văn bản sang ảnh được tính tương tự. Phân biệt mục tiêu này với tiền huấn luyện bị che. Trong đồ án, chỉ suy luận bằng trọng số đã có, không cập nhật tham số.

### 3. Chuẩn hóa điểm có ý nghĩa gì?

$\mu_e$ và $\sigma_e$ là trung bình, độ lệch chuẩn của toàn bộ điểm thuộc một mô hình đối với một truy vấn. $\varepsilon=10^{-6}$ tránh phép chia không ổn định. Bước này khác chuẩn hóa độ dài vectơ và không làm cho một phân bố bất kỳ trở thành phân bố chuẩn.

Nếu hai dãy chuẩn hóa đều có phương sai một và hệ số tương quan $r_{SB}$ thì

$$
\operatorname{Var}(F)=w^2+(1-w)^2+2w(1-w)r_{SB}.
$$

Đây là lý do tổng có trọng số không nhất thiết có phương sai một. Với $w=0{,}5$, phương sai bằng $(1+r_{SB})/2$. Nếu tổng là hằng số, không thể thu được phương sai một bằng chuẩn hóa; hằng số $\varepsilon$ chỉ giúp phép tính được xác định.

### 4. Ngưỡng theo độ dài video dựa vào đâu?

Mã dùng biểu thức tham chiếu với $n_v$ là số cảnh trong video:

$$
\tau_v=
\begin{cases}
0,& n_v<2,\\
\max\left\{0,\Phi^{-1}\left(\dfrac{n_v-0{,}375}{n_v+0{,}25}\right)\right\},&n_v\geq2.
\end{cases}
$$

$\Phi^{-1}$ là hàm nghịch đảo phân phối tích lũy chuẩn tắc. Biểu thức được dùng để xấp xỉ kỳ vọng cực đại của các biến chuẩn độc lập, không phải một ngưỡng xác suất đã được hiệu chỉnh trên dữ liệu thật. Trong hệ thống, điểm cảnh là cực đại của các điểm ảnh và các cảnh có thể tương quan, nên các giả định không được bảo đảm. Cần trình bày đây là quy tắc tham chiếu đang được thử nghiệm.

### 5. Quy hoạch động tính và truy vết ra sao?

Gọi $D_j(h)$ là điểm tốt nhất sau khi xét $j$ phần, với cảnh được gán cuối cùng là $h$. Đặt $\mathcal P(h)$ gồm các cảnh trước hoặc trùng $h$, cùng video và thỏa cửa sổ nếu bật:

$$
\begin{aligned}
H_{j-1}(h)&=\max\left\{0,\max_{u\in\mathcal P(h)}
\left[D_{j-1}(u)-\lambda(t_h-t_u)\right]\right\},\\
D_j(h)&=\max\left\{D_{j-1}(h),\;g_j(h)+H_{j-1}(h)\right\}.
\end{aligned}
$$

Hai nhánh của $D_j(h)$ là bỏ qua và gán phần hiện tại. Số $0$ trong $H$ cho phép bắt đầu một phương án mới. Khởi tạo $D_0(h)=-\infty$, cực đại trên tập rỗng bằng $-\infty$. Điểm tốt nhất của video là $\max\{0,\max_hD_J(h)\}$, bao gồm phương án bỏ qua mọi phần. Lưu lựa chọn và trạng thái trước để truy vết.

Với $J$ phần và $H$ cảnh trên toàn kho, khi không có cửa sổ, có thể dùng cực đại tích lũy để đạt $O(JH)$. Khi có cửa sổ, cách hiện thực bằng truy vấn cực đại trên đoạn có chi phí $O(JH\log H)$. Đây là chi phí căn chỉnh, chưa bao gồm mã hóa hoặc chấm điểm ảnh.

### 6. Những giới hạn cần trả lời chính xác

- Trọng số $w=0{,}5$ là mặc định, chưa chứng minh tối ưu hoặc luôn tốt hơn một mô hình đơn.
- Lấy cực đại trong cảnh giúp giữ dấu hiệu ngắn, nhưng cảnh nhiều ảnh có nhiều cơ hội đạt điểm cao ngẫu nhiên hơn.
- Thứ tự cảnh không giảm cho phép nhiều phần cùng gán vào một cảnh; chưa xác nhận thứ tự hành động bên trong cảnh ấy.
- Cửa sổ $W$ giới hạn từng cặp phần được gán liên tiếp; tổng thời lượng của chuỗi có thể lớn hơn $W$.
- Tổng khoảng cách giữa các phần liên tiếp bằng khoảng từ phần được gán đầu đến phần cuối, khi các thời điểm có thứ tự. Các vị trí trung gian vẫn ảnh hưởng tính hợp lệ theo cửa sổ.
- Với hỏi đáp, hệ thống tìm cảnh chứa bằng chứng để người dùng quan sát, không tự sinh đáp án.
- Kiểm thử phần mềm đạt không thay thế đánh giá chất lượng truy hồi trên tập có nhãn.

## C. Điều chỉnh khi tập nói

Nếu quá thời gian, rút phần mô tả công nghệ lưu trữ và giao diện ở Chương 4. Giữ lại định nghĩa bài toán, cosine, chuẩn hóa và kết hợp điểm, hàm điểm theo thời gian và ý nghĩa của quy hoạch động. Không đưa toàn bộ công thức ở phần B vào phần nói chính.

Nếu còn thời gian, dừng ngắn ở các công thức để chỉ rõ đầu vào, phép tính và ý nghĩa đầu ra. Ưu tiên giải thích chính xác thay vì bổ sung nhiều thuật ngữ.
