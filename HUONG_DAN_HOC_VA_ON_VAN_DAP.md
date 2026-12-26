# CẨM NANG HỌC HIỂU DỰ ÁN PT05 & ÔN THI VẤN ĐÁP (Học phần 004759)

> **Mục tiêu của tài liệu này:** Giúp bạn không chỉ *có* một dự án đạt mức **Xuất sắc (90–100% ở mọi tiêu chí A1–A7)**, mà còn **hiểu tận gốc bản chất** từng con số, từng biểu đồ, từng dòng code tự cài để tự tin đạt điểm tối đa phần **Trình bày & Chạy minh họa (B – 1,0đ)** và **Vấn đáp cá nhân (C1 + C2 – 4,0đ)**.

---

## PHẦN 1. BỨC TRANH TỔNG THỂ: DỰ ÁN PT05 PHÂN TÍCH CÁI GÌ VÀ NHƯ THẾ NÀO?

Hãy nhớ câu thần chú của đề cương: **"Câu hỏi nghiệp vụ dẫn dắt phân tích"** (không phải chạy thử thuật toán rời rạc). Toàn bộ 5 notebook + 1 dashboard đi theo đúng mạch **CRISP-DM** của một câu chuyện dữ liệu xuyên suốt:

```text
[D1: Câu hỏi của đơn vị vận hành Capital Bikeshare]
  ├── Q1: Thời tiết, giờ, loại ngày ảnh hưởng nhu cầu ra sao? Tổ hợp nào tạo cao/thấp điểm?
  ├── Q2: Dự báo được lượt thuê theo giờ (vãng lai + đăng ký) & cảnh báo sớm giờ cao điểm không?
  ├── Q3: Có những kiểu ngày 24h nào? Xu hướng 2011→2012, mùa vụ và ngày bão bất thường ra sao?
  └── Q4: Điều phối xe và bảo dưỡng vào khung giờ nào để tối ưu vận hành?
        │
        ▼
[D2 – Notebook 01] Khám sức khỏe dữ liệu gốc → phát hiện 4 "căn bệnh" ẩn (lỗi nhãn mùa, 165 giờ thiếu, windspeed=0, hum=0)
        │
        ▼
[D3 – Notebook 02] Chữa bệnh có bằng chứng (so sánh 4 cách điền gió, chứng minh điền 0 bảo toàn bão Sandy), tạo đặc trưng mới, kiểm định Chi², giảm chiều PCA (24h→3 PC giữ 88,5%)
        │
        ▼
[D4a – Notebook 03] Tự cài Apriori (=100% mlxtend) → tìm tổ hợp điều kiện gây Cao điểm & Thấp điểm, loại 80 luật giả bằng Lift & Kulczynski
        │
        ▼
[D4b – Notebook 04] Chia Train/Test theo thời gian (0% rò rỉ) → Dự đoán số lượt thuê (HGB Poisson đạt R²=0,905 lập lịch / 0,958 tác nghiệp 1h) + Tách riêng vãng lai/đăng ký + Tự cài k-NN & GNB phân lớp giờ cao điểm (RF Recall=94,8%)
        │
        ▼
[D4c – Notebook 05] Phân cụm 731 ngày×24h (K-Means/Ward/DBSCAN) ra 4 kiểu ngày vận hành + Phân rã STL phát hiện đúng bão Sandy, Irene, bão tuyết + Dự báo chuỗi thời gian SARIMAX vs HGB
        │
        ▼
[D5–D6 – Dashboard] Gói toàn bộ thành Dashboard 1 màn hình cho người quản lý + Công cụ mô phỏng dự báo 24h + 4 khuyến nghị định lượng
```

---

## PHẦN 2. GIẢI THÍCH CHI TIẾT TỪNG NOTEBOOK (HỌC ĐẾN ĐÂU HIỂU SÂU ĐẾN ĐÓ)

### 📘 Notebook 01 – Hiểu nghiệp vụ & Hiểu dữ liệu (`01_hieu_du_lieu.ipynb` – D1 & D2)
- **Phân tích cái gì?** Kiểm tra cấu trúc 2 tệp `hour.csv` (17.379 giờ) và `day.csv` (731 ngày), xác định 4 thang đo (định danh, thứ bậc, khoảng, tỉ lệ), lập **Báo cáo sức khỏe dữ liệu trước xử lý**, thống kê mô tả và vẽ 10 biểu đồ khám phá.
- **4 phát hiện "ăn tiền" nhất ở D2 (nếu thầy hỏi bạn tìm thấy gì đặc biệt trong dữ liệu?):**
  1. **Phát hiện lỗi nhãn `season` trong `Readme.txt` gốc:** `Readme.txt` ghi `1: springer`, nhưng đối chiếu với `dteday` và nhiệt độ cho thấy `season=1` là `21/12–20/03` (nhiệt độ TB **12,3°C** – lạnh nhất năm → là **Mùa Đông**!), `2` là Xuân (22,3°C), `3` là Hè (29,0°C – nóng nhất), `4` là Thu (17,3°C). Nếu không kiểm chứng mà tin tài liệu gốc, mọi diễn giải mùa đều sai!
  2. **Thiếu ẩn theo dòng (không có `NaN` nhưng thiếu 165 giờ / 17.544 giờ):** 59,4% (98/165 giờ) rơi vào **2–5h sáng** (lúc không có khách thuê nên hệ thống không ghi dòng 0), và 36 giờ rơi vào **29–30/10/2012 (siêu bão Hurricane Sandy)**.
  3. **`windspeed = 0` chiếm 12,54% (2.180 dòng)** và có khoảng trống hoàn toàn từ `0` đến `6,0` → nghi là mã hóa thiếu bằng 0. Còn `hum = 0` (22 dòng) rơi gọn vào 1 ngày duy nhất `10/03/2011` → lỗi cảm biến.
  4. **Phân phối `cnt` lệch phải mạnh (`skew = 1,28`)**, trung bình `189,5` > trung vị `142`; **505 giờ vượt ngưỡng IQR (642 lượt/giờ)** đều là giờ cao điểm đi làm thật (8h, 17–18h năm 2012) → **tuyệt đối không xóa ngoại lệ**.
  5. **Hai nhóm khách đối lập:** Khách đăng ký chiếm **81,2%** tổng lượt thuê (đi làm 2 đỉnh 8h & 17–18h); khách vãng lai chiếm **18,8%** (tập trung giữa ngày nghỉ/cuối tuần 10–17h và cực kỳ nhạy cảm với nhiệt độ – gần 0 khi <10°C, vọt mạnh 25–33°C rồi giảm khi quá nóng >35°C).

---

### 📗 Notebook 02 – Chuẩn bị dữ liệu (`02_chuan_bi_du_lieu.ipynb` – D3)
- **Phân tích cái gì?** Biến dữ liệu thô thành 4 tệp sạch (`hour_clean.csv`, `hour_full_grid.csv`, `daily_clean.csv`, `daily_24h_matrix.csv`) và chứng minh mọi quyết định bằng số liệu trước/sau.
- **Các kỹ thuật & lý do quyết định bạn cần nắm chắc:**
  1. **So sánh 4 cách xử lý `windspeed = 0`:** (A) Giữ 0, (B) Trung vị nhóm `(season, hr)`, (C) Nội suy theo thời gian, (D) Random Forest Imputer.
     - *Tại sao chọn C (Nội suy thời gian)?* Nhìn Biểu đồ 11: Cách B và D dồn giá trị điền vào đúng giữa (11–15 km/h) tạo đỉnh giả, trong khi `wind=0` thường xuất hiện cạnh những giờ lặng gió/gió nhẹ (6–8 km/h). Nội suy thời gian giữ mượt tính liên tục vật lý theo giờ liền kề và **không hề sử dụng biến mục tiêu `cnt`** (không rò rỉ).
  2. **Tại sao tách ra 2 tệp (`hour_clean` 17.379 dòng vs `hour_full_grid` 17.544 dòng điền `cnt=0`)?**
     - Không bơm giá trị giả vào dữ liệu huấn luyện D4a/D4b (`hour_clean`).
     - Với D4c (Phân cụm 731×24 và Chuỗi thời gian), bắt buộc mọi ngày đều đủ 24 giờ. Ta chứng minh bằng Biểu đồ 12: nếu **nội suy tuyến tính `cnt`** vào ngày bão Sandy `29/10/2012`, tổng lượt thuê ảo vọt lên **1.229 lượt** trong khi thực tế cả ngày chỉ có **22 lượt** (sai gấp **55,9 lần**!). Điền `cnt = 0` giữ tổng 2 năm = **3.292.679**, khớp 100% `day.csv`.
  3. **Kiểm tra dư thừa bằng Tương quan & $\chi^2$:**
     - Biến số: `temp_C` và `atemp_C` có Spearman $\rho = 0,99$ → **loại `atemp_C`**.
     - Biến phân loại: Kiểm định $\chi^2$ + Cramér's V cho thấy `season`–`mnth` (V=0,90) và `weekday`–`workingday` (V=0,94) phụ thuộc rất chặt; `khung_gio` là yếu tố gắn mạnh nhất với `muc_nhu_cau` (V=0,56, $p=0$).
  4. **Tại sao mã hóa chu kỳ `sin`/`cos` cho giờ, tháng, thứ?** Vì nếu để số thuần `hr`, máy tưởng `23h` và `0h` xa nhau nhất (`|23 - 0| = 23`), trong khi thực tế chúng chỉ cách nhau 1 giờ! Chiếu lên đường tròn lượng giác $(\sin(2\pi h/24), \cos(2\pi h/24))$ giúp `23h` nằm sát cạnh `0h`.
  5. **Giảm chiều (MI vs PCA):**
     - **Lựa chọn đặc trưng (Mutual Information):** Giữ tên biến gốc, thấy `hr`, `hr_cos`, `hr_sin`, `discomfort_idx`, `temp_C` giàu thông tin nhất.
     - **Trích xuất đặc trưng (PCA trên 731 ngày × 24 giờ):** Giảm từ **24 chiều xuống 2 thành phần chính giữ 85,1% phương sai**, xuống **3 thành phần giữ 88,5% phương sai**!

---

### 📙 Notebook 03 – Khai phá mẫu & Luật kết hợp (`03_luat_ket_hop.ipynb` – D4a)
- **Phân tích cái gì?** Rời rạc hóa mỗi giờ thành 1 giao dịch 7 mục (`Mua`, `TT`, `Nhiet`, `Am`, `Gio`, `Ngay`, `NhuCau`), tự cài Apriori, đối chiếu `mlxtend` và lọc luật nghiệp vụ.
- **Hiểu sâu thuật toán `apriori_tu_cai` (để giải thích từng dòng khi vấn đáp):**
  1. **Quét $L_1$:** Đếm tần suất từng mục đơn lẻ, giữ lại mục có `count >= min_sup * N`.
  2. **Bước Join (Ghép):** Ghép từng cặp tập phổ biến kích thước $k-1$ có hợp kích thước đúng bằng $k$ để tạo tập ứng viên $C_k$.
  3. **Bước Prune (Tỉa theo Tính chất Apriori):** *Nếu một tập kích thước $k$ là phổ biến thì MỌI tập con kích thước $k-1$ của nó đều phải phổ biến.* Nhờ dòng code `all(frozenset(sub) in L_prev for sub in combinations(c, k - 1))`:
     - Ở tầng $k=3$: ghép được 1.260 ứng viên → **tỉa bỏ ngay 710** (56%) trước khi quét dữ liệu!
     - Ở tầng $k=4$: ghép 980 → **tỉa bỏ 884** (90%)!
     - Ở tầng $k=5$: ghép 109 → **tỉa bỏ 105** (96%)!
  4. **Đối chiếu `mlxtend`:** Đạt **416 tập phổ biến** và **390 luật** (tại `min_sup=0,05, min_conf=0,60`), khớp tuyệt đối `mlxtend.apriori` và `mlxtend.fpgrowth` với sai số lớn nhất **`0.00e+00`**!
- **Tại sao không chỉ dùng Support & Confidence mà phải dùng thêm Lift, Kulczynski, Cosine, IR?**
  - Trong dữ liệu ta phát hiện **80 luật giả** có `Confidence ≥ 65%` nhưng `Lift ≈ 1,01` (VD: `Mua=Xuân → Ngay=LamViec`, conf = 69,5% chỉ vì quanh năm ngày làm việc vốn đã chiếm 68,3%!).
  - **Lift** loại được luật độc lập (`Lift ≤ 1`), nhưng Lift bị ảnh hưởng bởi giao dịch *null* (những giao dịch không chứa cả A lẫn B). Vì vậy ta dùng thêm **Kulczynski** (`0.5*(P(B|A) + P(A|B))` – bất biến null) kết hợp **IR** (đo độ chênh lệch độ phổ biến giữa A và B) và kiểm định $\chi^2$ ($p < 0,001$).
- **Phát hiện nghiệp vụ nổi bật:**
  - `Gio=ChieuDiLam + Ngay=LamViec + Nhiet_Nong → NhuCau=Cao` (`conf=98,4%`, `Lift=2,97`, `Kulc=0,54`) → cao điểm cực đại.
  - `Gio=Dem + Ngay=LamViec → NhuCau=Thap` (`sup=16,6%`, `conf=98,8%`, `Lift=2,96`, `Kulc=0,74`) → **khung giờ vàng bảo dưỡng**.
  - Tách riêng nhóm khách: `DangKy=Cao` gắn với `Ngay=LamViec + Sang/ChieuDiLam`; `VangLai=Cao` gắn với `Ngay=CuoiTuan + GiuaNgay + Nhiet_Am/Nong`.

---

### 📕 Notebook 04 – Phân lớp và Dự đoán (`04_phan_lop_du_doan.ipynb` – D4b, TRỌNG TÂM PT05)
- **Nguyên tắc sống còn chống rò rỉ dữ liệu (Mục 8.4):**
  - Chia **Train (`01/2011–08/2012`, 14.491 giờ)** và **Test (`09/2012–12/2012`, 2.888 giờ)** theo **trình tự thời gian** ngay từ bước đầu.
  - Mọi `StandardScaler`, `OneHotEncoder`, ngưỡng cao điểm `Q75 = 267`, tham số mô hình, và ngưỡng quyết định `threshold = 0,21` đều chỉ học/tối ưu trên **Train** (dùng `TimeSeriesSplit(n_splits=5)`).
- **Nhánh 1 – Dự đoán số lượt thuê (Regression):**
  - So sánh 6 họ mô hình: Baseline (`MAE=94,8, R²=0,595`) → Ridge thô (`86,1`) → Ridge log1p (`65,0, R²=0,804`) → k-NN tự cài (`76,2`, khớp `sklearn` sai số `0.00e+00`) → Decision Tree (`58,5`) → Random Forest (`54,7` gộp / `53,6` tách nhóm) → **HistGradientBoosting Poisson (`MAE=44,2, RMSE=67,1, R²=0,905`)**.
  - **Điểm nâng cao cực sâu (dễ ghi điểm tối đa vấn đáp):** *Tại sao dùng `loss="poisson"` cho `HistGradientBoosting` lại tốt hơn biến đổi `log1p`?* Vì `cnt` là dữ liệu đếm không âm; khi huấn luyện trên $\log(1+y)$ rồi lấy mũ ngược $e^{\hat{z}}-1$, theo **bất đẳng thức Jensen** ($E[e^Z] > e^{E[Z]}$), dự báo sẽ thiên về trung bình nhân nên luôn **đánh giá thấp các đỉnh cao điểm**. Hàm mất mát Poisson tối ưu trực tiếp log-likelihood của biến đếm nên khử thiên lệch này, kéo MAE từ `48,7` xuống **`44,2`** ($R^2$ tăng lên **`0,905`**)!
  - **Mô hình tách riêng `casual` & `registered`:** Cải thiện trực tiếp Random Forest (`54,7 → 53,6`, $R^2$ tăng `0,859 → 0,866`), đồng thời ở HGB cho phép tách cơ cấu dự báo `casual` ($R^2 \approx 0,84$) và `registered` ($R^2 \approx 0,88$) phục vụ định vị khu vực điều phối (khu văn phòng vs khu du lịch).
  - **Kịch bản Tác nghiệp trước 1 giờ (thêm `lag_1h, lag_2h, lag_24h, lag_168h, roll_24h`):** Đạt **MAE = 27,8, RMSE = 44,4, $R^2 = 0,958$**!
  - **Phân tích lỗi:** Sai số lớn nhất rơi vào giờ đỉnh (8h, 17–18h) và các ngày sự kiện đột biến thiếu trong biến `holiday` như **Black Friday (23/11/2012)** và **bão Sandy (29–30/10/2012)**.
- **Nhánh 2 – Phân lớp "Giờ cao điểm" (Classification):**
  - Nhãn `cao_diem = 1` nếu `cnt ≥ 267` (Q75 tính trên Train → Train có 25,1% dương).
  - **Tự lập trình 2 thuật toán (`KNNClassifierTuCai` và `GaussianNBTuCai`):**
    - `KNNClassifierTuCai`: Tính nhanh ma trận bình phương khoảng cách Euclid $\|x-y\|^2 = \|x\|^2 + \|y\|^2 - 2x\cdot y$, lấy $k$ láng giềng gần nhất bằng `argpartition`, tính tỉ lệ lớp 1 làm xác suất → khớp **100%** `KNeighborsClassifier` (chênh xác suất `0.00e+00`).
    - `GaussianNBTuCai`: Với mỗi lớp $c$, ước lượng trung bình $\mu_{c,j}$, phương sai $\sigma^2_{c,j} + \epsilon$ và cộng log-tiên nghiệm $\log P(c)$ với log-mật độ chuẩn $\sum_j \log \mathcal{N}(x_j \mid \mu_{c,j}, \sigma^2_{c,j})$, chuẩn hóa bằng log-sum-exp → khớp **100%** `GaussianNB` (chênh xác suất `2.55e-15`).
  - **Tinh chỉnh ngưỡng (Threshold Tuning) cho Random Forest:** Nhờ `class_weight="balanced_subsample"` và chọn ngưỡng tối ưu F1 qua OOF `TimeSeriesSplit` trên Train (`thr = 0,21`), **Random Forest** nâng Recall từ 68% lên **94,8%** (chỉ bỏ sót 56/1.076 giờ cao điểm!), **F1 = 0,884**, **ROC-AUC = 0,975**, **PR-AUC = 0,957**!

---

### 📓 Notebook 05 – Phân cụm & Khai phá Chuỗi thời gian (`05_phan_cum_chuoi_thoi_gian.ipynb` – D4c & D5–D6)
- **Phần A – Phân cụm 731 ngày theo biểu đồ 24 giờ:**
  - **Hai góc nhìn chuẩn hóa:**
    - *Thuần hình dáng (Tỉ trọng % mỗi giờ trong ngày):* Đỉnh Silhouette đạt **0,501** tại `k = 2` → chứng minh khách quan 2 nhịp sinh học: **Ngày đi làm 2 đỉnh** vs **Ngày nghỉ 1 đỉnh**.
    - *Vận hành thực tế (Z-score giữ cả quy mô + hình dáng):* Elbow gãy ở `k = 4` (Silhouette = **0,362**), tách thành **4 kiểu ngày vận hành**:
      - `C1 (135 ngày – 18,5%)`: Làm việc cao điểm mùa ấm 2012 (TB **6.973 lượt/ngày**, 100% năm 2012, 99,3% ngày làm việc).
      - `C2 (259 ngày – 35,4%)`: Làm việc trung bình (TB **4.481 lượt/ngày**, 98,1% ngày làm việc).
      - `C3 (193 ngày – 26,4%)`: Thấp điểm mùa lạnh/mưa (TB **2.022 lượt/ngày**, nhiệt độ TB 12,8°C).
      - `C4 (144 ngày – 19,7%)`: Nghỉ/Cuối tuần cao điểm mùa ấm (TB **5.559 lượt/ngày**, 0% ngày làm việc, **33,6% khách vãng lai**, 1 đỉnh giữa trưa!).
  - **So sánh 3 thuật toán:** K-Means, Agglomerative (Ward + Dendrogram, độ đồng nhất ARI rất cao), và **DBSCAN** trên PCA-5D (dùng biểu đồ k-distance chọn `eps=1,99`, tự động tách ra **32 ngày dị biệt**).
- **Phần B – Khai phá Chuỗi thời gian:**
  - **Phân rã STL (`period=7`):** Xu hướng (Trend) tăng mạnh từ ~1.500 lên >7.000 lượt/ngày (+63% năm 2012); mùa vụ tuần rõ rệt; kiểm định **ADF** xác nhận chuỗi gốc **không dừng** ($p = 0,34$), sai phân bậc 1 **đạt tính dừng** ($p = 10^{-21}$); **ACF/PACF** có đỉnh lặp đúng chu kỳ 7 ngày.
  - **Phát hiện bất thường (Rolling Z-score + STL Residual):** Gắn cờ đúng **19/731 ngày (2,6%)**, bắt trúng các sự kiện lịch sử thực tế tại Washington D.C.: **Siêu bão Sandy (29/10/2012: 22 lượt, `stl_z = -25,3`)**, **Bão Irene (27/08/2011)**, **Bão tuyết tháng 1/2011**, **Giáng sinh & bão tuyết 12/2012**.
  - **So sánh dự báo cấp ngày (Test 09–12/2012):** Holt-Winters thuần chuỗi thời gian (không có thời tiết) gặp khó khi trời trở lạnh mùa thu–đông (`MAE = 1.790`); thêm biến ngoại sinh thời tiết vào **SARIMAX** giảm mạnh sai số xuống `MAE = 1.085 (R² = 0,52)`; cộng gộp 24h từ **HGB** đạt `MAE = 912 (R² = 0,73)` và **HGB + Lag** đạt `MAE = 305 (R² = 0,966)`!

---

## PHẦN 3. ÔN VẤN ĐÁP C1 – CÂU HỎI "NẾU THAY ĐỔI ... THÌ KẾT QUẢ RA SAO?" (2,0 điểm)

Giảng viên rất thích hỏi dạng *"What-if"* về quyết định của nhóm. Đây là 8 câu hỏi sát sườn nhất cho PT05:

1. **Hỏi: Nếu xóa 505 ngoại lệ `cnt > 642` bằng quy tắc IQR ở D3 thì điều gì xảy ra?**
   - *Đáp:* 99,8% số dòng này rơi vào giờ cao điểm (8h, 17–18h) năm 2012. Nếu xóa đi, mô hình dự đoán sẽ **mù hoàn toàn với giờ cao điểm** (dự báo kịch trần ở ~640 trong khi thực tế lên tới 977 lượt/giờ) → đội điều phối thiếu hụt nặng xe vào khung giờ quan trọng nhất.
2. **Hỏi: Nếu dùng `train_test_split(..., shuffle=True)` hoặc chuẩn hóa `StandardScaler` trên toàn bộ bảng trước khi chia tập thì sao?**
   - *Đáp:* Gây **rò rỉ dữ liệu (data leakage)**. Xáo trộn ngẫu nhiên làm mô hình dùng giờ 16h và 18h cùng ngày để đoán giờ 17h khiến MAE giảm ảo nhưng thất bại khi triển khai dự báo tương lai. Fit `StandardScaler` trên toàn bộ bảng làm rò rỉ trung bình/độ lệch chuẩn của tập Test vào quá trình huấn luyện.
3. **Hỏi: Nếu đưa `casual` hoặc `registered` vào làm đặc trưng dự đoán `cnt` thì kết quả ra sao?**
   - *Đáp:* Rò rỉ biến mục tiêu (target leakage) vì `cnt = casual + registered`! Khi dự báo cho giờ tương lai ta chưa biết `casual`/`registered`, nên mô hình sẽ cho $R^2 \approx 1$ giả tạo nhưng vô dụng trong thực tế. Cách đúng là huấn luyện **2 mô hình riêng** dự báo `casual` và `registered` từ lịch + thời tiết rồi cộng lại.
4. **Hỏi: Nếu tăng `min_sup` từ `0,05` lên `0,12` hoặc giảm xuống `0,01` trong Apriori thì sao?**
   - *Đáp:* Tăng lên `0,12` làm số tập phổ biến tụt từ 416 xuống dưới 90, mất sạch các quy luật quý giá về cuối tuần và thời tiết mưa/lạnh. Giảm xuống `0,01` làm bùng nổ hàng nghìn luật vụn vặt (nhiều nhiễu, dễ overfitting và chạy chậm). *(Mở Tab 3 trên Dashboard kéo thanh trượt `min_sup` chứng minh trực tiếp!)*
5. **Hỏi: Nếu phân cụm K-Means 24 giờ mà KHÔNG chuẩn hóa trước (hoặc đổi từ Z-score sang Tỉ trọng theo ngày) thì khác nhau thế nào?**
   - *Đáp:* Với ma trận 24 giờ, các giờ đêm có độ lệch chuẩn ~15 còn giờ 17h có độ lệch chuẩn ~230 (gấp 15 lần!). Nếu không chuẩn hóa, khoảng cách Euclid bị chi phối gần như hoàn toàn bởi 2–3 giờ cao điểm. Chuẩn hóa **Tỉ trọng theo ngày** loại bỏ quy mô tăng trưởng 2011→2012 để gom thuần theo hình dáng (tách rất sạch `k=2` Silhouette 0,501), còn **Z-score** giữ cả quy mô để tách `k=4` kịch bản vận hành.
6. **Hỏi: Tại sao Random Forest phân lớp giờ cao điểm ban đầu có ROC-AUC 0,975 nhưng Recall chỉ 68%, còn sau khi tinh chỉnh ngưỡng lại đạt Recall 94,8%?**
   - *Đáp:* Vì trên tập Train, lớp cao điểm chỉ chiếm 25% (mất cân bằng 1:3) nên với ngưỡng mặc định `0,50`, mô hình rất bảo thủ (Precision 95% nhưng bỏ sót 32% giờ cao điểm). Khi tối ưu ngưỡng `threshold = 0,21` qua CV trên tập Train, ta đánh đổi một chút Precision (giảm xuống 82,8%) để kéo Recall vọt lên **94,8%** và F1 lên **0,884** — phù hợp với chi phí nghiệp vụ (bỏ sót giờ cháy xe tốn kém hơn cảnh báo dư nhẹ).
7. **Hỏi: Nếu dùng nội suy tuyến tính thay vì điền 0 cho 165 giờ thiếu dòng thì ảnh hưởng gì?**
   - *Đáp:* Các giờ thiếu đa số ở 2–5h sáng và bão Sandy (29–30/10/2012). Nội suy tuyến tính sẽ nối thẳng qua tâm bão tạo ra **+3.601 lượt thuê ảo**, riêng ngày 29/10/2012 vọt từ **22 lượt thật lên 1.229 lượt ảo** (sai gấp 56 lần) và xóa mờ tín hiệu bất thường ở D4c!
8. **Hỏi: Vì sao Holt-Winters dự báo 4 tháng cuối 2012 tệ hơn SARIMAX và HGB?**
   - *Đáp:* Holt-Winters với chu kỳ 7 ngày chỉ biết mùa vụ tuần và xu hướng gần nhất (đang ở đỉnh tháng 8/2012), không biết rằng tháng 11–12 nhiệt độ giảm mạnh vào mùa đông! Khi bổ sung biến ngoại sinh thời tiết vào SARIMAX (và đặc biệt HGB phi tuyến), mô hình bám sát được nhịp giảm nhu cầu theo nhiệt độ.

---

## PHẦN 4. ĐÁP ÁN MẪU PHỤ LỤC D – NGÂN HÀNG CÂU HỎI VẤN ĐÁP CHƯƠNG 1–5 (C2 – 2,0 điểm)

*(Mỗi câu trình bày gọn 3 ý: Khái niệm chuẩn → Công thức/Cơ chế → Ví dụ ngay trong PT05)*

### Chương 1. Tổng quan (CLO1)
1. **Khai phá dữ liệu vs Phân tích dữ liệu vs Học máy:** *Phân tích dữ liệu* bao trùm từ câu hỏi nghiệp vụ, thống kê, trực quan hóa đến khuyến nghị; *Khai phá dữ liệu (Data Mining)* tập trung khám phá mẫu ẩn hữu ích trong dữ liệu lớn (luật kết hợp, phân cụm, bất thường); *Học máy (ML)* là tập hợp thuật toán học từ dữ liệu để dự đoán/phân lớp. Trong PT05, toàn bộ dự án là phân tích dữ liệu, Apriori/K-Means là khai phá dữ liệu, HGB/Random Forest là học máy.
2. **Quy trình KDD, CRISP-DM và SEMMA:** *KDD* (9 bước, thiên học thuật: chọn → tiền xử lý → biến đổi → khai phá → diễn giải); *SEMMA* (Sample–Explore–Modify–Model–Assess, của SAS, tập trung kỹ thuật mô hình, thiếu bước nghiệp vụ/triển khai); *CRISP-DM* (6 pha lặp: Hiểu nghiệp vụ → Hiểu dữ liệu → Chuẩn bị → Mô hình hóa → Đánh giá → Triển khai) phổ biến nhất vì lấy câu hỏi nghiệp vụ làm gốc và có vòng lặp phản hồi (như D2 phát hiện bão Sandy quay lại chỉnh D3/D4 trong PT05).
3. **Ứng dụng & Ví dụ ngành điện:** Giao thông đô thị (điều phối xe đạp PT05), bán lẻ (giỏ hàng), y tế, tài chính. Trong **ngành điện**: phân khúc khách hàng theo biểu đồ phụ tải 24h phục vụ biểu giá TOU, dự báo phụ tải ngày tới, phát hiện bất thường/tổn thất điện năng, dự báo công suất điện mặt trời.
4. **Mô hình DIKW & 4 loại phân tích:** *DIKW*: Data (số liệu thô `17.379` dòng) → Information (TB 189 lượt/giờ) → Knowledge (ngày đi làm 2 đỉnh, mưa giảm 46%) → Wisdom (bảo dưỡng 0–5h sáng, cấp xe trước 16h). *4 loại phân tích*: Mô tả (chuyện gì đã xảy ra – EDA), Chẩn đoán (tại sao – tương quan, luật kết hợp), Dự đoán (sẽ xảy ra gì – HGB/SARIMAX), Đề xuất (nên làm gì – khuyến nghị điều phối & mô phỏng Dashboard).
5. **Bốn thang đo:** *Định danh* (`season`, `workingday`: chỉ so sánh `=`, `≠`, đếm mode); *Thứ bậc* (`weathersit`: thêm `<`, `>`, trung vị – **không tính trung bình** vì khoảng cách giữa mức 1→2 không chắc bằng 3→4!); *Khoảng* (`temp_C` theo °C, `dteday`: thêm `+`, `−`, trung bình, độ lệch chuẩn, không có điểm 0 tuyệt đối); *Tỉ lệ* (`cnt`, `hum_pct`, `wind_kmh`: có điểm 0 tuyệt đối, làm đủ 4 phép toán & tỉ số).
6. **Tứ đồ Anscombe:** 4 bộ dữ liệu có cùng trung bình, phương sai, tương quan $r=0,816$ và đường hồi quy giống hệt nhau nhưng hình dạng phân bố hoàn toàn khác (tuyến tính, cong parabol, có ngoại lệ). Bài học: **không bao giờ chỉ nhìn bảng thống kê mà phải luôn vẽ biểu đồ** (như Biểu đồ 10 PT05 cho thấy quan hệ nhiệt độ–nhu cầu là đường cong chữ U ngược, không phải đường thẳng!).

### Chương 2. Tiền xử lý dữ liệu (CLO2)
1. **Tổng quát hóa dữ liệu & Phân cấp khái niệm:** Thay thế dữ liệu chi tiết bằng khái niệm mức cao hơn để dễ nhìn quy luật và chạy luật kết hợp. Ví dụ PT05: `hr (0–23)` → `khung_gio` (Đêm, Sáng đi làm, Giữa ngày, Chiều đi làm, Tối); `dteday` → `loai_ngay` (Làm việc, Cuối tuần, Lễ); `mnth` → `season_name` (Đông, Xuân, Hè, Thu).
2. **Tại sao cần làm sạch & Tiêu chí chất lượng:** "Rác vào → rác ra" (GIGO). 5 tiêu chí: Đầy đủ (Completeness), Chính xác (Accuracy), Nhất quán (Consistency), Hợp lý (Validity), Không trùng lặp (Uniqueness). PT05 đã kiểm tra toàn bộ tiêu chí này trước và sau xử lý (phát hiện lỗi mùa, `hum=0`, `windspeed=0`, 165 giờ thiếu).
3. **Tích hợp, Chuyển hóa & Kiểm tra dư thừa ($\chi^2$, tương quan):** Tích hợp ghép bảng qua khóa thực thể (`dteday` đối chiếu `hour.csv` vs `day.csv`). Phát hiện dư thừa: biến liên tục dùng hệ số tương quan $r$/$\rho$ (`temp` vs `atemp` = 0,99 → loại `atemp`); biến rời rạc dùng kiểm định $\chi^2 = \sum \frac{(O-E)^2}{E}$ và Cramér's V (`season`–`mnth` V=0,90).
4. **Giảm chiều – Lựa chọn đặc trưng vs Trích xuất đặc trưng:** Giảm chiều giúp tránh lời nguyền số chiều, giảm nhiễu/overfitting, tăng tốc và trực quan hóa 2D. *Lựa chọn đặc trưng* (Mutual Information, Correlation) chọn tập con biến gốc nên giữ nguyên ý nghĩa giải thích; *Trích xuất đặc trưng* (PCA) tổ hợp tuyến tính tạo trục mới trực giao tối đa hóa phương sai (PT05: PCA 24h → 2 trục PC1–PC2 giữ 85,1% phương sai).
5. **Xử lý thiếu & Khi nào dùng trung vị thay trung bình:** Thiếu ít/ngẫu nhiên có thể bỏ; biến số dùng trung bình (nếu đối xứng), trung vị (nếu lệch), nội suy thời gian (nếu chuỗi liên tục như `windspeed` và `hum` trong PT05), hoặc dự đoán bằng ML (RF Imputer). **Báo cáo trung vị thay trung bình** khi phân phối **lệch mạnh hoặc có ngoại lệ** (như `cnt` trong PT05: skew=1,28, TB 189,5 bị kéo lên bởi giờ cao điểm, còn trung vị 142 phản ánh đúng giờ thông thường hơn).
6. **Ngoại lệ (IQR, Z-score) & Tính tay Min-Max / Z-score:** IQR: ngoại lệ khi $< Q_1 - 1,5\text{IQR}$ hoặc $> Q_3 + 1,5\text{IQR}$ (`cnt > 642,5`). Z-score: $|z| = |x - \mu|/\sigma > 3$ (`cnt > 733,6`). Công thức tính tay: Min-Max $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}} \in [0,1]$; Z-score $z = \frac{x - \mu}{\sigma}$ (trung bình 0, độ lệch chuẩn 1).
7. **Các bước PCA & Lấy mẫu ngẫu nhiên vs Phân tầng:** PCA: (1) Chuẩn hóa Z-score → (2) Ma trận hiệp phương sai → (3) Tìm trị riêng $\lambda_i$ & vector riêng → (4) Sắp giảm dần $\lambda_i$, chọn $k$ thành phần sao cho $\sum_{i=1}^k \lambda_i / \sum \lambda_j \ge 80\%$, chiếu dữ liệu sang không gian mới. *Lấy mẫu ngẫu nhiên đơn giản* mọi phần tử có xác suất chọn bằng nhau (có thể mất cân bằng nhóm hiếm); *Lấy mẫu phân tầng (Stratified)* giữ đúng tỉ lệ từng lớp/nhóm con. (Với dữ liệu chuỗi thời gian như PT05, ta chia tập theo mốc thời gian thay vì lấy mẫu ngẫu nhiên!).

### Chương 3. Mẫu thường xuyên, Luật kết hợp & Tương quan (CLO3)
1. **Support, tập phổ biến, tập đóng, tập cực đại:** $\text{sup}(X) = \frac{|\{t : X \subseteq t\}|}{N}$. *Tập phổ biến*: $\text{sup}(X) \ge \text{min\_sup}$. *Tập đóng (Closed)*: phổ biến và không có tập cha trực tiếp nào cùng support (bảo toàn 100% thông tin support). *Tập cực đại (Maximal)*: phổ biến và không có tập cha nào phổ biến (gọn hơn nhưng mất thông tin support của tập con).
2. **Sinh luật mạnh:** Từ mỗi tập phổ biến $I$ ($|I|\ge 2$), tách thành mọi cặp rỗng-khác $(A, B)$ với $A \cup B = I, A \cap B = \emptyset$, giữ luật thỏa $\text{conf}(A\to B) = \frac{\text{sup}(I)}{\text{sup}(A)} \ge \text{min\_conf}$.
3. **Vì sao luật mạnh có thể gây hiểu lầm?** Vì `confidence` bỏ qua độ phổ biến của vế phải $P(B)$. Nếu $P(B)$ quá cao (VD `Ngay=LamViec` = 68,3% trong PT05), hầu như mọi vế trái đều kéo `conf` lên ~69% dù độc lập hoàn toàn (`Lift ≈ 1,01`) → phải kiểm tra tương quan bằng **Lift** và **$\chi^2$**.
4. **Tính chất Apriori:** Mọi tập con không rỗng của một tập phổ biến đều phải phổ biến (hay: nếu một tập không phổ biến thì mọi tập cha của nó đều không phổ biến). Dùng để **tỉa ứng viên $C_k$** trước khi quét CSDL (trong PT05 đã tỉa 710/1.260 ứng viên ở $k=3$ và 884/980 ở $k=4$!).
5. **FP-Growth khác Apriori & Khi nào nhanh hơn rõ rệt?** Apriori phải sinh ứng viên và quét CSDL nhiều lần ($k$ vòng). FP-Growth nén CSDL vào cây tiền tố **FP-Tree** chỉ với **2 lần quét** rồi khai phá đệ quy không sinh ứng viên. FP-Growth nhanh hơn rõ rệt khi **số lượng mục duy nhất rất lớn** (hàng trăm–hàng nghìn mã hàng, giao dịch dài, `min_sup` nhỏ); khi chỉ có 25 mục như PT05 thì `mlxtend.apriori` vector hóa bằng numpy vẫn rất nhanh (`0,03s`).
6. **Lift vs Kulczynski & Vai trò của IR:** Lift $= \frac{P(A\cup B)}{P(A)P(B)}$ chịu ảnh hưởng bởi số giao dịch *null* (không chứa A lẫn B). **Kulczynski** $= \frac{1}{2}(P(B|A) + P(A|B))$ là độ đo **bất biến null** (chỉ phụ thuộc giao dịch chứa A hoặc B). Kết hợp với **IR** $= \frac{|P(A)-P(B)|}{P(A)+P(B)-P(A\cup B)} \in [0,1]$: nếu `Kulc` cao (~0,5–0,75) và `IR` không quá sát 1, quan hệ hai chiều cân bằng và đáng tin (VD `Gio=Dem + Ngay=LamViec → NhuCau=Thap` có `Kulc=0,74, IR=0,49`).

### Chương 4. Phân lớp và Dự đoán (CLO4)
1. **Phân lớp dữ liệu (Classification):** Học có giám sát ánh xạ đặc trưng $X$ vào **nhãn rời rạc** $y$ (trong PT05: `gio_cao_diem` $\in \{0, 1\}$).
2. **Ứng dụng phân lớp:** Cảnh báo giờ cao điểm thiếu xe (PT05), phát hiện gian lận, cảnh báo sinh viên nguy cơ bỏ học, chẩn đoán y tế, lọc thư rác.
3. **Các phương pháp & Tính Entropy / Information Gain / Gini:** Cây quyết định, Naïve Bayes, k-NN, Logistic Regression, SVM, Neural Network, Ensemble (Random Forest, Gradient Boosting).
   - $\text{Entropy}(D) = -\sum p_i \log_2 p_i$; $\text{Gini}(D) = 1 - \sum p_i^2$; $\text{Gain}(D, A) = \text{Entropy}(D) - \sum \frac{|D_v|}{|D|}\text{Entropy}(D_v)$. (Khi nút thuần khiết 100% 1 lớp → Entropy = 0, Gini = 0; 50–50 nhị phân → Entropy = 1, Gini = 0,5).
4. **Dự đoán (Regression) vs Phân lớp:** Phân lớp dự đoán nhãn rời rạc (đo bằng F1, Recall, ROC-AUC); Dự đoán số dự đoán giá trị liên tục (`cnt` trong PT05, đo bằng MAE, RMSE, $R^2$, RMSLE).
5. **Các phương pháp dự đoán điển hình:** Hồi quy tuyến tính/Ridge, k-NN hồi quy, Cây hồi quy, Random Forest, Gradient Boosting (HistGradientBoosting Poisson đạt kết quả tốt nhất ở PT05).
6. **Trực quan hóa kết quả phân lớp cho người không chuyên:** Dùng **Cây quyết định rút gọn** (`plot_tree` độ sâu 3 – đọc như sơ đồ nếu–thì), **Ma trận nhầm lẫn** có nhãn tiếng Việt dễ hiểu (Bình thường / Cao điểm), **Tầm quan trọng thuộc tính**, và nút mô phỏng cảnh báo màu xanh/đỏ trên Dashboard.
7. **Confusion Matrix, Precision, Recall, F1, ROC-AUC & Vì sao Accuracy đánh lừa:**
   - $\text{Precision} = \frac{TP}{TP+FP}$ (độ chính xác khi báo dương), $\text{Recall} = \frac{TP}{TP+FN}$ (độ phủ lớp dương thật), $F_1 = \frac{2PR}{P+R}$.
   - Nếu lớp dương chỉ chiếm 5%, mô hình "lười" luôn đoán 0 vẫn đạt **Accuracy = 95%** nhưng **Recall = 0%** (vô dụng hoàn toàn!).
8. **Holdout, k-fold CV & Tránh rò rỉ dữ liệu:** Holdout chia 1 lần Train/Test; k-fold chia $k$ phần xoay vòng đánh giá để chọn siêu tham số ổn định hơn (với chuỗi thời gian PT05 dùng **`TimeSeriesSplit`** để không bao giờ dùng tương lai huấn luyện quá khứ!). Tránh rò rỉ: chia tập **trước**, gói mọi `Scaler`/`Encoder` vào `Pipeline` fit chỉ trên Train, không dùng tập Test để chọn tham số hay ngưỡng.

### Chương 5. Phân cụm & Chuỗi thời gian (CLO5)
1. **Phân cụm vs Phân lớp:** Phân lớp là học **có giám sát** (có sẵn nhãn $y$); Phân cụm là học **không giám sát** (không có nhãn, tự gom đối tượng tương đồng vào cụm dựa trên khoảng cách – trong PT05 gom 731 ngày theo vector 24 giờ).
2. **Các phương pháp Chương 5:** *Chuỗi thời gian* (phân rã xu hướng–mùa vụ STL, làm mượt Holt-Winters, ARIMA/SARIMAX, phát hiện bất thường Rolling Z-score); *Đồ thị* (độ trung tâm bậc/trung gian/PageRank); *Mạng xã hội* (phát hiện cộng đồng Louvain, homophily).
3. **Thuật toán K-Means, chọn $k$ & Hạn chế:** Khởi tạo $k$ tâm → lặp 2 bước: (1) gán điểm vào tâm gần nhất, (2) cập nhật tâm bằng trung bình cụm → dừng khi hội tụ. Chọn $k$ bằng **Elbow** (điểm khuỷu WCSS) + **Silhouette** ($\in [-1, 1]$, càng gần 1 càng tách tốt). *Hạn chế:* phải chọn trước $k$, nhạy khởi tạo/ngoại lệ, chỉ tìm tốt cụm hình cầu lồi và bắt buộc chuẩn hóa trước.
4. **So sánh Phân cụm phân cấp (Hierarchical) & DBSCAN với K-Means:**
   - *Phân cấp (Ward):* Không cần chọn trước $k$, tạo cây **Dendrogram** dễ cắt ở nhiều mức, nhưng tốn bộ nhớ/thời gian $O(n^2)$ khi $n$ rất lớn.
   - *DBSCAN:* Gom theo mật độ (`eps`, `min_samples`), phát hiện được cụm hình dạng bất kỳ và tự gắn nhãn **nhiễu (`-1`)** cho ngoại lệ (PT05 tìm 32 ngày dị biệt!), nhưng nhạy với `eps` khi mật độ các cụm không đều.
5. **Phân rã chuỗi thời gian & Phát hiện bất thường:** Tách chuỗi $Y_t = T_t + S_t + R_t$ (Xu hướng + Mùa vụ + Phần dư) bằng STL. Bất thường là điểm có phần dư $R_t$ hoặc Rolling Z-score vượt ngưỡng ($|z|>2,3$ và $|r|>3,5\sigma$) → PT05 nhận diện chính xác 19 ngày bão Sandy, bão Irene, bão tuyết và lễ lớn.
6. **Độ đo trung tâm & Cộng đồng mạng xã hội (kiến thức chung Chương 5):** *Degree* (số kết nối trực tiếp), *Betweenness* (tần suất nằm trên đường đi ngắn nhất – nút cầu nối), *PageRank* (tầm ảnh hưởng dựa trên uy tín láng giềng); *Phát hiện cộng đồng* (Louvain tối ưu Modularity $Q$ – gom nhóm kết nối nội bộ dày hơn bên ngoài).
7. **Đánh giá phân cụm khi không có nhãn:** Dùng các **chỉ số nội tại (internal validation)** đo độ chặt trong cụm vs độ tách giữa các cụm: **Silhouette Score** (cao hơn = tốt hơn), **Davies–Bouldin Index** (thấp hơn = tốt hơn), **Calinski–Harabasz Index** (cao hơn = tốt hơn), cộng với đánh giá **ý nghĩa nghiệp vụ của chân dung cụm**.

---

## PHẦN 5. KỊCH BẢN CHẠY MINH HỌA 5 PHÚT & LƯU Ý LIÊM CHÍNH HỌC THUẬT

### ⏱️ Kịch bản chạy minh họa 5 phút (Mục 7 – Bước 2)
1. **Phút 0–2 (Tab 1 – Tổng quan 1 màn hình):** Khởi chạy `streamlit run dashboard/app.py`. Giới thiệu 5 KPI và 4 biểu đồ. Thử thao tác lọc **Nhóm khách = Khách vãng lai** rồi đổi sang **Khách đăng ký** để giảng viên thấy ngay sự biến đổi ngoạn mục từ 1 đỉnh cuối tuần sang 2 đỉnh ngày làm việc!
2. **Phút 2–3,5 (Tab 2 – Mô phỏng Dự báo & Điều phối):** Chọn kịch bản *Ngày làm việc, tháng 9, 17h, 26°C, Trời quang* → thấy ngay cảnh báo đỏ cao điểm (>800 lượt/giờ, 90% khách đăng ký), sau đó đổi sang *3h sáng* hoặc *Mưa/tuyết* → hệ thống tự chuyển sang khung giờ bảo dưỡng / giảm tải.
3. **Phút 3,5–5 (Tab 3 – Đổi tham số trực tiếp):** Kéo thanh trượt `min_sup` (`0,05 → 0,08`) và `Số cụm k` (`4 → 2` với chế độ *Tỉ trọng 24h*) ngay trên màn hình để đáp ứng tức thì yêu cầu thử nghiệm tham số của giảng viên!

### ⚠️ Lưu ý quan trọng về Liêm chính học thuật (Mục 3.5) & Danh sách nộp bài (Mục 3.4)
- **Khai báo sử dụng AI (bắt buộc trong Phụ lục báo cáo):** Ghi rõ công cụ AI đã sử dụng, mục đích (giải thích khái niệm, rà soát thiết kế pipeline, gỡ lỗi, hỗ trợ trực quan hóa), và phần áp dụng.
- **Phần tự lập trình (`apriori_tu_cai`, `KNNClassifierTuCai`, `GaussianNBTuCai`):** Bạn cần đọc hiểu kỹ từng dòng, tự chạy thử nghiệm, viết lại/chú thích theo phong cách của nhóm và chắc chắn giải thích được từng dòng code khi bảo vệ.
- **Sản phẩm cần hoàn thiện thêm ngoài mã nguồn để nộp gói `.zip`:**
  1. Báo cáo viết `.docx` và `.pdf` (25–35 trang, Times New Roman 13, đúng cấu trúc 8 chương ở Mục 5, trích đoạn mã tự cài ≤ 30 dòng/đoạn, chèn các biểu đồ từ thư mục `figures/` kèm 1–2 câu diễn giải bên dưới mỗi hình).
  2. Slide trình bày (≤ 15 slide) theo mạch *Câu hỏi → Dữ liệu → Phát hiện → Khuyến nghị*.
  3. Ảnh chụp màn hình hoặc video ngắn (≤ 3 phút) của Dashboard.
  4. Bảng phân công và đánh giá đóng góp có chữ ký (Phụ lục B).
  5. Đặt tên tệp nén đúng quy cách: `BCCD_004759_<Lớp>_Nhom<XX>_PT05.zip`.
