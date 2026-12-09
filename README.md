# Histogram Studio — Xử lý ảnh số

Ứng dụng desktop Python để khảo sát histogram và nâng cao ảnh bằng OpenCV, NumPy, Matplotlib và PyQt5. Ảnh được xử lý hoàn toàn trên máy; không gửi ảnh đến dịch vụ trực tuyến.

## 1. Thiết kế và kiến trúc

```text
main.py ──> gui.py ──┬── histogram.py
                     ├── enhancement.py ──> histogram.py
                     ├── threshold.py ────> histogram.py
                     ├── evaluation.py ───> histogram.py
                     └── database.py ─────> MySQL + thư mục data/
```

| Tệp | Trách nhiệm |
|---|---|
| `main.py` | Khởi tạo QApplication và cửa sổ chính. |
| `gui.py` | Menu, xem ảnh/zoom, biểu đồ Matplotlib, thông số, lưu ảnh và chạy xử lý trong QThread. |
| `histogram.py` | Tự đếm histogram, chuẩn hóa và cộng dồn; quản lý các kênh và chuyển ảnh xám. |
| `enhancement.py` | Tự cài kéo giãn, cân bằng histogram và CLAHE. |
| `threshold.py` | Tìm ngưỡng Otsu bằng phương sai liên lớp. |
| `evaluation.py` | Mean, độ lệch chuẩn, entropy và PSNR. |
| `database.py` | Lưu ảnh đã xử lý và dữ liệu thí nghiệm vào MySQL. |
| `setup_mysql.py` | Tạo database (nếu thiếu) và khởi tạo các bảng MySQL. |
| `tests/test_algorithms.py` | Kiểm thử thuật toán cốt lõi. |
| `tests/test_database.py` | Kiểm thử lưu trữ với kết nối MySQL giả lập, không cần server. |
| `examples/run_six_cases.py` | Sinh sáu bộ ảnh và histogram thử nghiệm. |

OpenCV dùng thứ tự **BGR** nội bộ cho ảnh màu. Ảnh được chuyển sang RGB riêng khi đưa lên Qt/Matplotlib; khi lưu, thứ tự BGR ban đầu được giữ nguyên. Ảnh xám giữ dạng mảng hai chiều. Đầu vào hiện hỗ trợ JPG, JPEG, PNG, BMP 8-bit; ảnh PNG có alpha được chuyển thành BGR.

## 2. Nền tảng xử lý ảnh

- **Ảnh số và pixel:** ảnh số là ma trận mẫu rời rạc. Mỗi phần tử là một pixel; ảnh màu có nhiều giá trị kênh tại mỗi vị trí.
- **Ảnh xám:** mỗi pixel biểu diễn độ sáng. Với ảnh 8-bit, mức 0 là đen, 255 là trắng và có 256 mức.
- **Ảnh màu RGB/BGR:** cùng ba thành phần đỏ, lục, lam nhưng thứ tự lưu khác nhau. OpenCV đọc ảnh theo BGR; nếu tráo thứ tự kênh khi hiển thị hoặc lưu sẽ sai màu.
- **HSV:** H mô tả sắc độ, S độ bão hòa, V độ sáng. Điều chỉnh V thường giữ sắc độ tốt hơn việc kéo giãn độc lập từng kênh B/G/R.
- **YCrCb:** Y biểu diễn độ chói, Cr/Cb biểu diễn thành phần màu. Cân bằng Y giúp điều chỉnh độ sáng/độ tương phản mà ít làm biến đổi màu hơn cân bằng từng kênh RGB.
- **Độ sáng và tương phản:** độ sáng liên quan vị trí phân bố mức xám; tương phản liên quan mức độ phân tán. Mean mô tả xu hướng sáng, còn độ lệch chuẩn mô tả độ phân tán.
- **Histogram:** biểu diễn số pixel tại mỗi mức cường độ. Histogram dồn về một vùng thường gợi ý dải sáng hẹp; nó không giữ vị trí không gian nên hai ảnh khác nội dung vẫn có thể có histogram giống nhau.

Vì vậy, các thao tác màu của chương trình ưu tiên kênh sáng V hoặc Y. Otsu cần một ảnh xám nên chuyển BGR sang grayscale trước khi tính.

## 3. Nguyên lý thuật toán

### 3.1 Histogram

Với ảnh xám có `N` pixel, histogram tại mức `k` là:

`h(k) = số pixel có cường độ k`, với `k ∈ {0, …, 255}`.

Chương trình khởi tạo 256 ô đếm bằng 0, duyệt từng pixel và tăng `h[pixel] += 1`. Ảnh màu được đếm riêng từng kênh B, G, R; có thể chọn biểu diễn độ sáng tổng hợp (ảnh xám chuyển từ BGR). Trục X là mức cường độ 0–255.

### 3.2 Histogram chuẩn hóa

`p(k) = h(k) / N`.

Chương trình tự cộng tổng số pixel rồi chia từng bin cho tổng đó. Tổng các xác suất bằng 1; trục Y của biểu đồ là tỷ lệ pixel.

### 3.3 Histogram tích lũy

`C(k) = Σ(i=0..k) h(i)`.

Chương trình duyệt histogram từ mức 0 đến 255 và cộng dồn từng bin, không gọi hàm CDF có sẵn. Chế độ tích lũy trong giao diện dùng tổng đếm tích lũy, có thể kiểm tra giá trị cuối cùng bằng tổng số pixel. Đây là CDF chưa chuẩn hóa; CDF chuẩn hóa là `C(k)/N`.

### 3.4 Kéo giãn histogram

Với `Imin < Imax`:

`I'(x,y) = round((I(x,y) - Imin) × 255 / (Imax - Imin))`.

Nếu ảnh đồng nhất (`Imin = Imax`), kết quả là bản sao của ảnh, tránh chia cho 0. Với ảnh màu, chuyển BGR → HSV, kéo giãn kênh V rồi chuyển lại để hạn chế thay đổi sắc độ.

### 3.5 Cân bằng histogram thủ công

1. Tính histogram `h(k)` và CDF `C(k)`.
2. Tìm `Cmin`, là CDF đầu tiên có pixel.
3. Tạo bảng tra cứu:

   `LUT(k) = round((C(k) - Cmin) × 255 / (N - Cmin))`.

4. Ánh xạ mọi pixel qua LUT.

Ảnh xám được cân bằng trực tiếp. Ảnh màu chuyển BGR → YCrCb, chỉ cân bằng kênh sáng Y, giữ Cr/Cb và chuyển ngược lại. Nếu ảnh chỉ có một mức sáng thì giữ nguyên.

### 3.6 CLAHE

CLAHE được cài đặt thủ công: chia ảnh thành các ô (*tiles*), tính histogram từng ô, cắt các bin vượt ngưỡng `max(floor(ClipLimit × số_pixel_ô / 256), 1)`, phân phối lại phần dư, tạo LUT từ CDF và nội suy bilinear LUT giữa bốn ô lân cận cho từng pixel. `Clip Limit` và kích thước lưới ô `Tile Grid Size` chỉnh được trên giao diện. Ảnh màu chỉ áp dụng lên kênh Y của YCrCb.

### 3.7 Otsu

Otsu tìm ngưỡng `t` chia histogram thành lớp nền `[0,t]` và lớp đối tượng `(t,255]`. Với trọng số lớp `w0,w1` và trung bình lớp `μ0,μ1`, chọn ngưỡng cực đại hóa:

`σ²_between(t) = w0(t) × w1(t) × (μ0(t) - μ1(t))²`.

Chương trình tự tính histogram, duyệt 255 ngưỡng khả dĩ, cập nhật trọng số/tổng từng lớp rồi chọn phương sai liên lớp lớn nhất; pixel lớn hơn ngưỡng được gán 255, còn lại 0. Không gọi hàm threshold/Otsu dựng sẵn. Nếu ảnh đồng nhất, không tồn tại hai lớp hợp lệ; dùng ngưỡng 0 làm giá trị dự phòng. Ảnh màu được đổi xám trước khi phân ngưỡng.

### 3.8 Danh sách thuật toán tự cài đặt

- **Histogram xám và B/G/R:** duyệt từng pixel, tự tăng bin tương ứng.
- **Histogram chuẩn hóa:** tự tính tổng pixel và chia từng bin.
- **Histogram tích lũy:** tự cộng dồn từ mức 0 đến 255.
- **Histogram stretching:** tự tìm min/max, tạo LUT tuyến tính và ánh xạ pixel.
- **Histogram equalization:** tự tính CDF, tìm CDF đầu tiên khác 0, tạo LUT và ánh xạ pixel.
- **CLAHE:** tự chia tile, clip và phân phối lại histogram, tạo LUT cục bộ, nội suy bilinear.
- **Otsu:** tự tìm ngưỡng tối đa hóa phương sai liên lớp, tự tạo ảnh nhị phân.
- **Mean, standard deviation, entropy, PSNR:** tự tính bằng các vòng lặp và công thức.

Không gọi `cv2.calcHist`, `cv2.equalizeHist`, `cv2.createCLAHE`, `cv2.threshold` hay `np.bincount`/`np.cumsum`. OpenCV chỉ được dùng làm tiện ích chuyển không gian màu; NumPy cấp mảng và các phép toán nền tảng để lưu/ánh xạ dữ liệu, không thay thế các thuật toán trên.

### Lưu đồ chung

```text
Đọc ảnh uint8
     │
     ├─ Ảnh xám ───────────────> tính histogram / xử lý trực tiếp
     │
     └─ Ảnh màu BGR
            ├─ Histogram ──────> tách B, G, R hoặc chuyển xám
            ├─ Stretch/CLAHE ──> HSV (V) hoặc YCrCb (Y) → xử lý → đổi lại
            ├─ Equalization ───> YCrCb (Y) → CDF/LUT → đổi lại
            └─ Otsu ───────────> xám → CDF/σ² liên lớp → ảnh nhị phân
```

## 4. Cài đặt và chạy trên Windows

Mở PowerShell tại thư mục dự án:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Nếu PowerShell chặn kích hoạt môi trường ảo, có thể gọi trực tiếp:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

## 5. Lưu và so sánh nhiều lần chạy bằng MySQL

Chương trình lưu **dữ liệu tra cứu trong MySQL**, còn ảnh PNG được lưu trên đĩa để tránh đưa các tệp ảnh lớn vào BLOB. Thư mục `data/` chứa `originals/` và `results/`; CSDL chỉ lưu đường dẫn tương đối nên có thể sao lưu cả CSDL lẫn thư mục `data/`.

- `image_records`: một bản ghi cho mỗi ảnh gốc duy nhất (khử trùng lặp theo SHA-256), thông tin kích thước, Mean/độ lệch chuẩn/entropy và histogram gốc.
- `processing_runs`: một bản ghi cho mỗi lần chạy, liên kết ảnh gốc với thuật toán, tham số, nguồn đầu vào, ngưỡng Otsu, chỉ số kết quả, PSNR so với ảnh gốc, histogram kết quả và đường dẫn ảnh PNG.
- Histogram lưu dạng JSON gồm 256 số đếm cho mỗi kênh. Có thể dựng lại normalized/cumulative histogram từ số đếm này.
- Nút **Lưu kết quả vào CSDL** lưu một lần chạy; **Lịch sử / so sánh nhiều ảnh** liệt kê tối đa 500 lần chạy và cho xem hai ảnh kết quả cùng các chỉ số.

Theo cấu hình mặc định, chương trình kết nối MySQL tại `127.0.0.1:3306` bằng tài khoản `root`, mật khẩu trống và database `xla_histogram`. Nếu dùng đúng cấu hình này, khởi tạo và chạy trực tiếp:

```powershell
python setup_mysql.py
python main.py
```

Database và các bảng được tạo tự động; tài khoản cần quyền `CREATE DATABASE` nếu database chưa tồn tại, cùng quyền `CREATE TABLE`. Nếu dùng cấu hình MySQL khác, có thể ghi đè mặc định bằng biến môi trường:

```powershell
$env:XLA_DB_HOST = "127.0.0.1"
$env:XLA_DB_PORT = "3306"
$env:XLA_DB_USER = "xla_app"
$env:XLA_DB_PASSWORD = "mat_khau_cua_ban"
$env:XLA_DB_NAME = "xla_histogram"
python setup_mysql.py
python main.py
```

Nếu database đã tồn tại, tài khoản cần quyền `SELECT`, `INSERT` và `CREATE TABLE`. Có thể tạo database trước bằng MySQL Workbench; khi đó tài khoản không cần quyền `CREATE DATABASE`. Nếu MySQL không chạy hoặc tài khoản sai, trạng thái kết nối sẽ hiện trên thanh trạng thái; những chức năng xử lý ảnh khác vẫn dùng được.

Khi so sánh hai ảnh khác nhau, Mean/độ lệch chuẩn/entropy là số đo riêng của từng kết quả. PSNR được lưu theo từng lần chạy so với ảnh gốc tương ứng; không tính PSNR trực tiếp giữa hai nội dung ảnh khác nhau.

## 6. Hướng dẫn kiểm thử

Chạy kiểm thử thuật toán:

```powershell
python -m unittest discover -s tests -v
```

Sinh bộ kiểm thử tái lập gồm sáu ảnh đầu vào, sáu ảnh kết quả, sáu biểu đồ histogram trước/sau và báo cáo CSV:

```powershell
python examples\run_six_cases.py
```

Mặc định kết quả nằm trong `examples\results\`. Mỗi trường hợp có `_input.png`, `_result.png`, `_histogram.png`; `summary.csv` ghi phương pháp, Mean, độ lệch chuẩn, entropy, PSNR, ngưỡng Otsu (nếu có) và nhận xét.

| Ca kiểm thử | Dữ liệu | Phép xử lý | Kết quả cần quan sát |
|---|---|---|---|
| 1 | Ảnh màu tổng hợp, tương phản thấp | Kéo giãn | Histogram độ sáng hẹp trước xử lý được mở rộng; xem biến đổi màu. |
| 2 | Ảnh màu sáng | Cân bằng histogram | Phân bố độ sáng thay đổi; kiểm tra ảnh có tránh cháy sáng hay không. |
| 3 | Ảnh màu tối | CLAHE | Chi tiết cục bộ rõ hơn; chú ý nhiễu. |
| 4 | Ảnh xám tương phản thấp | Kéo giãn | Mức xám được trải rộng trên dải 0–255. |
| 5 | Ảnh xám có gradient chiếu sáng | CLAHE | So sánh tương phản cục bộ ở vùng tối/sáng. |
| 6 | Ảnh xám hai lớp | Otsu | Histogram có hai cụm; ảnh nhị phân và ngưỡng tự động được tạo. |

Đây là ảnh tổng hợp tái lập để kiểm tra thuật toán, không thay thế đánh giá bằng ảnh thực. Khi bảo vệ, mở từng `_input.png` trong ứng dụng, chạy phép xử lý tương ứng và đối chiếu kết quả/biểu đồ của giao diện với các tệp được sinh.

Trong giao diện, histogram hiển thị một biểu đồ lớn cho mỗi lần xem; tab **RGB gộp** chồng ba đường màu trong cùng biểu đồ, còn tab **B**, **G** hoặc **R** chỉ hiển thị kênh tương ứng. Ảnh xám có tab **Xám**. Đường dạng bậc và vùng tô thể hiện phân bố rời rạc. **Log Y** mặc định bật theo lựa chọn; bỏ chọn để dùng thang tuyến tính. Thang logarit chỉ đổi cách hiển thị trục Y, không làm thay đổi dữ liệu histogram.

Kiểm thử giao diện thủ công trên ảnh thực:

1. Mở một ảnh màu có vùng sáng và tối; xác nhận kích thước, số pixel và biểu đồ B/G/R.
2. Chuyển biểu diễn sang độ sáng, sau đó thử số lượng pixel, histogram chuẩn hóa và tích lũy. Tổng xác suất chuẩn hóa xấp xỉ 1; điểm tích lũy cuối bằng số pixel.
3. Chạy Kéo giãn và Cân bằng; xem biểu đồ, Mean, độ lệch chuẩn, entropy và PSNR. So sánh kết quả nhưng không dùng riêng một chỉ số để kết luận ảnh tốt hơn.
4. Thử CLAHE với nhiều Clip Limit/Tile Grid Size, rồi Lưu ảnh và mở lại tệp đã lưu.
5. Chạy Otsu; xác nhận ảnh kết quả trắng đen và ngưỡng được hiển thị.
6. Mở ảnh xám, chạy lại các phép toán; biểu đồ phải chỉ có một kênh xám.
7. Dùng một ảnh đồng nhất để xác nhận kéo giãn/cân bằng không chia cho 0; thử Hoàn tác và Khôi phục ảnh gốc.

## 7. Đánh giá, giới hạn và bảo vệ đề tài

- **Mean** mô tả độ sáng trung bình; ảnh sáng hơn không đồng nghĩa ảnh tốt hơn.
- **Standard deviation** mô tả độ phân tán tương phản; tăng quá cao có thể làm ảnh gắt hoặc khuếch đại nhiễu.
- **Entropy** đo độ đa dạng thông tin mức xám; entropy cao không tự động đồng nghĩa chất lượng thị giác cao.
- **PSNR** đo sai khác so với ảnh tham chiếu (ở đây là ảnh gốc sau chuyển xám); PSNR cao thường nghĩa là sai khác thấp, không đánh giá đầy đủ cảm nhận thị giác.

Mỗi thao tác mặc định lấy ảnh gốc làm đầu vào. Có thể chủ động bật “Đầu vào: Kết quả” để nối chuỗi thao tác. Hoàn tác khôi phục một kết quả trước đó; Khôi phục ảnh gốc xóa kết quả hiện tại. Các tác vụ xử lý chạy trong QThread để giao diện tiếp tục phản hồi. Việc mở/lưu ảnh và vẽ lại biểu đồ vẫn chạy ở luồng giao diện.

Kéo giãn theo min/max nhạy với ngoại lệ; cân bằng toàn cục có thể làm sáng/tối quá mức; CLAHE có thể tăng nhiễu; Otsu hoạt động tốt nhất khi histogram có thể chia tương đối rõ thành hai lớp. Hãy xem ảnh và biểu đồ cùng các chỉ số, không xem một metric là tiêu chuẩn chất lượng duy nhất.

Gợi ý trình bày theo sáu giai đoạn:

1. **Phân tích:** nêu đầu vào, đầu ra, ảnh 8-bit và biểu diễn histogram.
2. **Lý thuyết:** trình bày công thức histogram/CDF, LUT cân bằng, phương sai liên lớp Otsu và cơ chế clipping của CLAHE.
3. **Thiết kế:** giải thích vai trò từng module và lý do xử lý kênh sáng với ảnh màu.
4. **Cài đặt:** chỉ ra vòng lặp đếm histogram, ánh xạ LUT và vòng lặp chọn ngưỡng trong mã nguồn.
5. **Thực nghiệm:** chạy sáu ca ở trên, lưu ảnh và histogram trước/sau.
6. **Đánh giá:** nêu cả ưu/nhược điểm, Mean/độ lệch chuẩn/entropy/PSNR và nhấn mạnh không có metric đơn lẻ quyết định chất lượng cảm nhận.
