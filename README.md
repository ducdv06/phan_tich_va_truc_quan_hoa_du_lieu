# PT05 – Phân tích và dự báo nhu cầu xe đạp công cộng (BCCĐ 004759)

**Học phần:** Phân tích và Trực quan hóa Dữ liệu (004759) · Khoa Công nghệ Thông tin – Trường Đại học Điện lực  
**Dữ liệu:** UCI Bike Sharing Dataset (`data/raw/hour.csv`: 17.379 giờ; `data/raw/day.csv`: 731 ngày) – hệ thống Capital Bikeshare, Washington D.C. (2011–2012).  
**Trích dẫn bắt buộc:** Fanaee-T, H., & Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge.* Progress in Artificial Intelligence, 1–15. https://doi.org/10.1007/s13748-013-0040-3

---

## 1. Cấu trúc dự án

```text
BCCD_004759_PT05/
├── data/
│   ├── raw/                        # Dữ liệu gốc UCI (hour.csv, day.csv, Readme.txt)
│   └── processed/                  # Dữ liệu sạch đầu ra D3 (hour_clean, hour_full_grid, daily_clean, daily_24h_matrix)
├── notebooks/
│   ├── 01_hieu_du_lieu.ipynb       # D1–D2: Hiểu nghiệp vụ, sức khỏe dữ liệu trước xử lý, EDA (10 biểu đồ)
│   ├── 02_chuan_bi_du_lieu.ipynb   # D3: Làm sạch, so sánh xử lý thiếu, Chi-squared, Feature Eng, PCA/MI
│   ├── 03_luat_ket_hop.ipynb       # D4a: Apriori tự cài (=100% mlxtend), Lift/Kulczynski/Cosine/IR, lọc luật giả
│   ├── 04_phan_lop_du_doan.ipynb   # D4b: Dự đoán đa họ + tách casual/registered; Phân lớp (k-NN & GNB tự cài)
│   └── 05_phan_cum_chuoi_thoi_gian.ipynb  # D4c–D6: Phân cụm 24h (K-Means/Ward/DBSCAN), STL, bất thường, SARIMAX
├── dashboard/
│   └── app.py                      # D5–D6: Dashboard Streamlit + Plotly (1 màn hình + Mô phỏng + Đổi tham số trực tiếp)
├── models/
│   └── deploy_models.joblib        # Mô hình dự báo & cảnh báo cao điểm phục vụ Dashboard
├── figures/                        # 26 biểu đồ độ phân giải cao (01 → 26), tiêu đề nêu kết luận
├── reports/                        # Bảng CSV kết quả sức khỏe dữ liệu, luật kết hợp, dự đoán, phân lớp, cụm, bất thường
├── HUONG_DAN_HOC_VA_ON_VAN_DAP.md  # Cẩm nang học hiểu toàn bộ dự án & ôn vấn đáp C1–C2 (Phụ lục D)
├── requirements.txt
└── README.md
```

---

## 2. Hướng dẫn cài đặt và chạy lại từ đầu đến cuối

Cài đặt thư viện (Python ≥ 3.10):
```bash
pip install -r requirements.txt
```

Chạy tuần tự 5 notebook từ đầu đến cuối (`random_state = 42` được cố định trong mọi notebook):
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_hieu_du_lieu.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_chuan_bi_du_lieu.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_luat_ket_hop.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_phan_lop_du_doan.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_phan_cum_chuoi_thoi_gian.ipynb
```
Hoặc mở bằng `jupyter notebook` / VS Code và chạy lần lượt từng tệp `01` → `05`.

Khởi chạy Dashboard tương tác:
```bash
streamlit run dashboard/app.py
```

---

## 3. Tiến độ và kết quả nổi bật (Đối chiếu Tiêu chí D1)

| Notebook / Mô-đun | Giai đoạn | Trạng thái | Điểm nhấn & Kết quả chính |
|---|---|---|---|
| `01_hieu_du_lieu.ipynb` | D1–D2 | Hoàn thành | 4 câu hỏi nghiệp vụ, 5 tiêu chí định lượng; phát hiện **lỗi lệch 1 mùa trong `Readme.txt`** (`season=1` là Đông 12,3°C, không phải Xuân), 165 giờ thiếu (bão Sandy & 2–5h sáng), `windspeed=0` (12,5%), 10 biểu đồ |
| `02_chuan_bi_du_lieu.ipynb` | D3 | Hoàn thành | So sánh 4 cách xử lý `windspeed=0` & 2 cách xử lý 165 giờ thiếu (chứng minh điền 0 bảo toàn bão Sandy gấp 56 lần); kiểm định $\chi^2$ + loại `atemp` ($\rho=0,99$); PCA 24h→3 PC giữ **88,5%** phương sai; bảng sức khỏe trước/sau |
| `03_luat_ket_hop.ipynb` | D4a | Hoàn thành | **Tự cài Apriori** khớp **100%** `mlxtend` (sai số `0.00e+00`); loại **80 luật giả** (`conf ≥ 0,65, lift ≈ 1`); rút 100 luật mục tiêu (`Lift` tới **3,00**, `Kulczynski` tới **0,74**) + so sánh riêng Vãng lai vs Đăng ký |
| `04_phan_lop_du_doan.ipynb` | D4b | Hoàn thành | Chia Train/Test **theo thời gian** (0% rò rỉ) + `TimeSeriesSplit`; **HGB Poisson** đạt **MAE = 44,2, R² = 0,905** (Lập lịch trước) và **MAE = 27,8, R² = 0,958** (Tác nghiệp 1h); tách riêng `casual`/`registered`; **tự cài k-NN & Gaussian NB** khớp **100%** `sklearn`; **Random Forest (ngưỡng CV)** đạt **Recall = 94,8%, F1 = 0,884, ROC-AUC = 0,975** |
| `05_phan_cum_chuoi_thoi_gian.ipynb` | D4c–D6 | Hoàn thành | Phân cụm 731 ngày×24h (**K-Means, Ward+Dendrogram, DBSCAN**): Silhouette thuần hình dáng = **0,501** (2 đỉnh vs 1 đỉnh) và k=4 vận hành = **0,362**; STL + phát hiện đúng **19 ngày bất thường (2,6%)** (Bão Sandy, Irene, bão tuyết); so sánh Holt-Winters vs SARIMAX vs HGB |
| `dashboard/app.py` | D5–D6 | Hoàn thành | 1 màn hình tổng quan (5 KPI, 5 bộ lọc, 4 biểu đồ Plotly) + Tab **Mô phỏng Dự báo & Điều phối 24h** + Tab **Đổi trực tiếp `min_sup` & số cụm `k`** phục vụ chạy minh họa 5 phút |
