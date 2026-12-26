from pathlib import Path
from itertools import combinations
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="PT05 – Dashboard Điều phối Xe đạp Công cộng",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data/processed"
REP  = ROOT / "reports"
MOD  = ROOT / "models"

# Tương thích không cảnh báo cả Streamlit cũ (<1.50) và mới (>=1.50)
_ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
FULL_W = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}


@st.cache_data
def load_data():
    hour = pd.read_csv(PROC / "hour_clean.csv", parse_dates=["timestamp", "dteday"])
    daily = pd.read_csv(REP / "daily_clusters.csv", parse_dates=["dteday"])
    anoms = pd.read_csv(REP / "ts_anomalies.csv", parse_dates=["dteday"])
    mat24 = pd.read_csv(PROC / "daily_24h_matrix.csv", index_col=0)
    mat24.index = pd.to_datetime(mat24.index)
    reg_tbl = pd.read_csv(REP / "ket_qua_du_doan_regression.csv")
    cls_tbl = pd.read_csv(REP / "ket_qua_phan_lop.csv")
    ts_tbl  = pd.read_csv(REP / "ket_qua_chuoi_thoi_gian.csv")
    rules   = pd.read_csv(REP / "luat_ket_hop_nghiep_vu.csv")
    return hour, daily, anoms, mat24, reg_tbl, cls_tbl, ts_tbl, rules


@st.cache_resource
def load_models():
    return joblib.load(MOD / "deploy_models.joblib")


def apriori_live(transactions, min_sup=0.05, min_conf=0.60):
    """Chạy Apriori tự cài trực tiếp trên Dashboard để minh họa thay đổi min_sup/min_conf."""
    tx_sets = [frozenset(t) for t in transactions]
    n_tx = len(tx_sets)
    min_cnt = min_sup * n_tx
    counts = {}
    for t in tx_sets:
        for item in t:
            k1 = frozenset([item])
            counts[k1] = counts.get(k1, 0) + 1
    L_prev = {k: v / n_tx for k, v in counts.items() if v >= min_cnt}
    freq = dict(L_prev)
    k = 2
    while L_prev and k <= 4:
        prev_list = sorted(L_prev.keys(), key=lambda s: sorted(s))
        raw_c = {a | b for i, a in enumerate(prev_list) for b in prev_list[i+1:] if len(a | b) == k}
        pruned = [c for c in raw_c if all(frozenset(sub) in L_prev for sub in combinations(c, k - 1))]
        c_cnt = {c: 0 for c in pruned}
        for t in tx_sets:
            for c in pruned:
                if c.issubset(t):
                    c_cnt[c] += 1
        L_prev = {c: v / n_tx for c, v in c_cnt.items() if v >= min_cnt}
        freq.update(L_prev)
        k += 1

    targets = {frozenset(["NhuCau=Cao"]), frozenset(["NhuCau=Thap"])}
    rows = []
    for itemset, sup_ab in freq.items():
        if len(itemset) < 2:
            continue
        for B in targets:
            if B.issubset(itemset):
                A = itemset - B
                if A not in freq:
                    continue
                sup_a, sup_b = freq[A], freq[B]
                conf = sup_ab / sup_a
                if conf < min_conf:
                    continue
                conf_rev = sup_ab / sup_b
                lift = conf / sup_b
                kulc = 0.5 * (conf + conf_rev)
                ir = abs(sup_a - sup_b) / (sup_a + sup_b - sup_ab)
                rows.append({
                    "Điều kiện (Vế trái)": " + ".join(sorted(A)),
                    "Mức nhu cầu (Vế phải)": next(iter(B)),
                    "Support": round(sup_ab, 3),
                    "Confidence": round(conf, 3),
                    "Lift": round(lift, 3),
                    "Kulczynski": round(kulc, 3),
                    "IR": round(ir, 3),
                })
    return len(freq), pd.DataFrame(rows)


hour, daily, anoms, mat24, reg_tbl, cls_tbl, ts_tbl, rules_saved = load_data()
models = load_models()

# ==================== SIDEBAR BỘ LỌC TOÀN CỤC ====================
st.sidebar.title("🚲 Bộ lọc Điều phối PT05")
st.sidebar.caption("Capital Bikeshare · Washington D.C. (2011–2012)")

yr_opt = st.sidebar.multiselect("Năm", [2011, 2012], default=[2011, 2012])
season_opt = st.sidebar.multiselect("Mùa thực tế", ["Đông", "Xuân", "Hè", "Thu"], default=["Đông", "Xuân", "Hè", "Thu"])
day_opt = st.sidebar.multiselect("Loại ngày", ["Ngày làm việc", "Cuối tuần", "Ngày lễ"], default=["Ngày làm việc", "Cuối tuần", "Ngày lễ"])
tt_names = {1: "1 – Quang", 2: "2 – Sương/Mây", 3: "3 – Mưa/Tuyết"}
tt_opt = st.sidebar.multiselect("Thời tiết", [1, 2, 3], default=[1, 2, 3], format_func=lambda x: tt_names[x])
seg_col = st.sidebar.radio("Nhóm khách hàng phân tích", ["cnt", "registered", "casual"],
                           format_func=lambda x: {"cnt": "Tổng lượt thuê (cnt)", "registered": "Khách đăng ký", "casual": "Khách vãng lai"}[x])

# Áp dụng bộ lọc
f_hr = hour[
    (hour["yr"].map({0: 2011, 1: 2012}).isin(yr_opt)) &
    (hour["season_name"].isin(season_opt)) &
    (hour["loai_ngay"].isin(day_opt)) &
    (hour["weathersit_clean"].isin(tt_opt))
].copy()

f_day = daily[
    (daily["yr"].map({0: 2011, 1: 2012}).isin(yr_opt)) &
    (daily["season_name"].isin(season_opt)) &
    (daily["loai_ngay"].isin(day_opt))
].copy()

st.title("🚲 Dashboard Phân tích & Điều phối Nhu cầu Xe đạp Công cộng (PT05)")
st.caption("Học phần Phân tích và Trực quan hóa Dữ liệu (004759) · Quy trình CRISP-DM · UCI Bike Sharing Dataset (17.379 giờ / 731 ngày)")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Tổng quan Điều hành (1 màn hình)",
    "🎯 Mô phỏng Dự báo & Điều phối xe",
    "🧪 Chạy minh họa (Đổi min_sup & Số cụm k)",
    "📋 Đánh giá Mô hình & Khuyến nghị (D5–D6)",
])

# ==================== TAB 1: TỔNG QUAN 1 MÀN HÌNH ====================
with tab1:
    if len(f_hr) == 0:
        st.warning("Không có dữ liệu khớp với bộ lọc hiện tại. Vui lòng chọn ít nhất một giá trị ở mỗi mục bên trái.")
    else:
        best_reg = reg_tbl[reg_tbl["Kịch bản"] == "Lập lịch trước"].sort_values("MAE").iloc[0]
        best_cls = cls_tbl[cls_tbl["Mô hình phân lớp"].str.contains("Random Forest")].iloc[0]

        tot_val = int(f_hr[seg_col].sum())
        mean_val = float(f_hr[seg_col].mean())
        med_val = float(f_hr[seg_col].median())
        peak_hr = int(f_hr.groupby("hr")[seg_col].mean().idxmax())
        peak_avg = float(f_hr.groupby("hr")[seg_col].mean().max())
        reg_share = f_hr["registered"].sum() / max(f_hr["cnt"].sum(), 1) * 100

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Tổng lượt thuê (theo lọc)", f"{tot_val:,}", f"{len(f_hr):,} giờ quan sát")
        c2.metric("Trung bình / giờ", f"{mean_val:.1f}", f"Trung vị: {med_val:.0f}")
        c3.metric("Giờ cao điểm nhất", f"{peak_hr:02d}:00", f"TB {peak_avg:.0f} lượt/giờ")
        c4.metric("Tỉ trọng khách đăng ký", f"{reg_share:.1f}%", f"Vãng lai: {100-reg_share:.1f}%")
        c5.metric("Độ chính xác dự báo (Test)", f"R² = {best_reg['R2']:.3f}", f"MAE = {best_reg['MAE']:.1f} | Recall = {best_cls['Recall']:.1%}")

        col_l, col_r = st.columns(2)
        with col_l:
            prof = f_hr.groupby(["hr", "loai_ngay"], as_index=False)[seg_col].mean()
            fig1 = px.line(
                prof, x="hr", y=seg_col, color="loai_ngay", markers=True,
                color_discrete_sequence=["#0173B2", "#DE8F05", "#029E73"],
                labels={"hr": "Giờ trong ngày", seg_col: "Lượt thuê TB / giờ", "loai_ngay": "Loại ngày"},
                title="Q1: Ngày làm việc 2 đỉnh (8h & 17–18h); cuối tuần 1 đỉnh giữa trưa (13h)",
            )
            fig1.update_layout(height=310, margin=dict(l=10, r=10, t=42, b=10), legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig1, **FULL_W)

            # Biểu đồ Nhiệt độ – Nhu cầu
            tmp = f_hr.copy()
            tmp["temp_bin"] = (tmp["temp_C"] // 2) * 2 + 1
            tb = tmp.groupby("temp_bin").agg(val=(seg_col, "mean"), n=(seg_col, "size")).reset_index()
            tb = tb[tb["n"] >= 10]
            fig3 = px.area(
                tb, x="temp_bin", y="val", markers=True,
                color_discrete_sequence=["#C44E52"],
                labels={"temp_bin": "Nhiệt độ (°C)", "val": "Lượt thuê TB / giờ"},
                title="Q1: Nhu cầu tăng mạnh theo nhiệt độ tới ~33°C rồi giảm khi quá nóng",
            )
            fig3.update_layout(height=300, margin=dict(l=10, r=10, t=42, b=10))
            st.plotly_chart(fig3, **FULL_W)

        with col_r:
            hm = f_hr.pivot_table(index="hr", columns="weekday", values=seg_col, aggfunc="mean")
            day_lbls = {0: "CN", 1: "T2", 2: "T3", 3: "T4", 4: "T5", 5: "T6", 6: "T7"}
            hm = hm.rename(columns=day_lbls)
            fig2 = px.imshow(
                hm, color_continuous_scale="YlOrRd", aspect="auto",
                labels=dict(x="Thứ trong tuần", y="Giờ", color="Lượt/giờ"),
                title="Q1: Heatmap Giờ × Thứ xác định khung giờ cao điểm & bảo dưỡng (0–5h)",
            )
            fig2.update_layout(height=310, margin=dict(l=10, r=10, t=42, b=10))
            st.plotly_chart(fig2, **FULL_W)

            # Biểu đồ Chuỗi thời gian + Ngày bất thường + Cụm
            f_an = anoms[anoms["dteday"].isin(f_day["dteday"])]
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=f_day["dteday"], y=f_day[seg_col], mode="lines",
                                      line=dict(color="#4C72B0", width=1.4), name="Lượt thuê ngày"))
            an_pts = f_an[f_an["is_anomaly"] == 1]
            if len(an_pts) > 0 and seg_col == "cnt":
                fig4.add_trace(go.Scatter(
                    x=an_pts["dteday"], y=an_pts["cnt"], mode="markers",
                    marker=dict(color="#C44E52", size=7),
                    text=an_pts["su_kien_lich_su"],
                    hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Lượt thuê: %{y:,}<br>Sự kiện: %{text}<extra></extra>",
                    name="Ngày bất thường (STL/Z-score)",
                ))
            fig4.update_layout(
                title="Q3: Xu hướng tăng +63% (2011→2012) & nhận diện ngày bão/lễ bất thường",
                xaxis_title="Thời gian", yaxis_title="Lượt thuê / ngày",
                height=300, margin=dict(l=10, r=10, t=42, b=10), legend=dict(orientation="h", y=-0.25),
            )
            st.plotly_chart(fig4, **FULL_W)


# ==================== TAB 2: MÔ PHỎNG DỰ BÁO & ĐIỀU PHỐI ====================
with tab2:
    st.subheader("🎯 Công cụ Mô phỏng Dự báo & Gợi ý Điều phối xe theo giờ (Mô hình thật từ D4b)")
    st.caption("Nhập điều kiện lịch & dự báo thời tiết để dự báo số lượt thuê (tách riêng Vãng lai + Đăng ký) và cảnh báo giờ cao điểm.")

    p1, p2, p3, p4 = st.columns(4)
    sim_yr = p1.selectbox("Năm quy mô", [2012, 2011], index=0)
    sim_mnth = p1.slider("Tháng", 1, 12, 9)
    sim_hr = p2.slider("Giờ cần dự báo", 0, 23, 17)
    sim_daytype = p2.selectbox("Loại ngày", ["Ngày làm việc", "Cuối tuần", "Ngày lễ"])
    sim_temp = p3.slider("Nhiệt độ (°C)", 2.0, 40.0, 26.0, 0.5)
    sim_hum = p3.slider("Độ ẩm (%)", 15.0, 100.0, 55.0, 1.0)
    sim_wind = p4.slider("Tốc độ gió (km/h)", 4.0, 45.0, 12.0, 1.0)
    sim_tt = p4.selectbox("Tình trạng thời tiết", [1, 2, 3], format_func=lambda x: tt_names[x])

    # Ánh xạ tháng sang mùa thực tế đúng chuẩn D2-D3
    if sim_mnth in [12, 1, 2]: sim_season = 1
    elif sim_mnth in [3, 4, 5]: sim_season = 2
    elif sim_mnth in [6, 7, 8]: sim_season = 3
    else: sim_season = 4

    sim_wd = 1 if sim_daytype == "Ngày làm việc" else 0
    sim_hol = 1 if sim_daytype == "Ngày lễ" else 0
    sim_wknd = 1 if sim_daytype == "Cuối tuần" else 0
    sim_dow = 3 if sim_wd == 1 else (6 if sim_wknd == 1 else 1)

    def build_row(h_val):
        di = sim_temp - 0.55 * (1 - 0.01 * sim_hum) * (sim_temp - 14.5)
        return {
            "yr": 1 if sim_yr == 2012 else 0,
            "mnth": sim_mnth,
            "hr": h_val,
            "hr_wd": h_val + 24 * sim_wd,
            "season": sim_season,
            "weekday": sim_dow,
            "workingday": sim_wd,
            "holiday": sim_hol,
            "is_weekend": sim_wknd,
            "is_rush_hour": 1 if (sim_wd == 1 and h_val in [7, 8, 9, 17, 18, 19]) else 0,
            "weathersit_clean": sim_tt,
            "temp_C": sim_temp,
            "hum_pct": sim_hum,
            "wind_kmh": sim_wind,
            "discomfort_idx": di,
            "hr_sin": np.sin(2 * np.pi * h_val / 24),
            "hr_cos": np.cos(2 * np.pi * h_val / 24),
            "mnth_sin": np.sin(2 * np.pi * sim_mnth / 12),
            "mnth_cos": np.cos(2 * np.pi * sim_mnth / 12),
            "dow_sin": np.sin(2 * np.pi * sim_dow / 7),
            "dow_cos": np.cos(2 * np.pi * sim_dow / 7),
        }

    sim_24 = pd.DataFrame([build_row(h_i) for h_i in range(24)])[models["tree_feats"]]
    pred_c_24 = np.clip(models["m_casual"].predict(sim_24), 0, None)
    pred_r_24 = np.clip(models["m_registered"].predict(sim_24), 0, None)
    pred_t_24 = pred_c_24 + pred_r_24
    prob_pk_24 = models["clf_peak"].predict_proba(sim_24)[:, 1]

    p_cas, p_reg, p_tot, p_pk = pred_c_24[sim_hr], pred_r_24[sim_hr], pred_t_24[sim_hr], prob_pk_24[sim_hr]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Tổng dự báo lúc {sim_hr:02d}:00", f"{p_tot:.0f} lượt/giờ")
    k2.metric("Khách đăng ký dự báo", f"{p_reg:.0f} lượt", f"{p_reg/max(p_tot,1)*100:.0f}% tổng")
    k3.metric("Khách vãng lai dự báo", f"{p_cas:.0f} lượt", f"{p_cas/max(p_tot,1)*100:.0f}% tổng")
    k4.metric("Xác suất Giờ cao điểm", f"{p_pk*100:.1f}%", f"Ngưỡng Q75 = {models['peak_threshold']:.0f} lượt/h")

    prob_thr = models.get("prob_threshold", 0.50)
    if p_pk >= prob_thr:
        area_note = "khu văn phòng / ga tàu điện (đi làm)" if sim_wd == 1 else "khu công viên / điểm du lịch (khách vãng lai)"
        st.error(f"🚨 **CẢNH BÁO CAO ĐIỂM (Xác suất {p_pk:.0%} ≥ ngưỡng {prob_thr:.0%}):** Cần điều phối tăng cường xe tối đa tới {area_note} trước {max(sim_hr-1,0):02d}:00! Ước tính cần dự phòng tối thiểu **{int(p_tot*1.15)} lượt xe sẵn sàng**.")
    elif p_tot <= 60:
        st.success(f"🛠️ **KHUNG GIỜ VÀNG BẢO DƯỠNG:** Nhu cầu dự báo rất thấp ({p_tot:.0f} lượt/giờ). Lý tưởng để thu gom bảo trì và tái phân bổ đội xe.")
    else:
        st.info(f"✅ **MỨC VẬN HÀNH BÌNH THƯỜNG:** Duy trì phân bổ xe tiêu chuẩn (~{int(p_tot)} lượt/giờ), theo dõi cập nhật dự báo thời tiết 1 giờ trước cao điểm.")

    fig_sim = go.Figure()
    fig_sim.add_trace(go.Bar(x=list(range(24)), y=pred_r_24, name="Khách đăng ký", marker_color="#0173B2"))
    fig_sim.add_trace(go.Bar(x=list(range(24)), y=pred_c_24, name="Khách vãng lai", marker_color="#DE8F05"))
    fig_sim.add_hline(y=models["peak_threshold"], line_dash="dash", line_color="#C44E52",
                      annotation_text=f"Ngưỡng cao điểm ({models['peak_threshold']:.0f})")
    fig_sim.add_vline(x=sim_hr, line_dash="dot", line_color="black", annotation_text=f"Giờ đang chọn ({sim_hr}h)")
    fig_sim.update_layout(
        barmode="stack", height=360,
        title=f"Đường cong dự báo 24 giờ cho kịch bản: {sim_daytype}, Tháng {sim_mnth}/{sim_yr}, {sim_temp}°C, {tt_names[sim_tt]}",
        xaxis_title="Giờ trong ngày (0–23h)", yaxis_title="Lượt thuê dự báo / giờ",
    )
    st.plotly_chart(fig_sim, **FULL_W)


# ==================== TAB 3: CHẠY MINH HỌA TRỰC TIẾP ====================
with tab3:
    st.subheader("🧪 Chạy minh họa thay đổi tham số trực tiếp (Phục vụ Bước 2 – 5 phút thi BCCĐ)")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 1. Luật kết hợp – Apriori tự cài (Đổi `min_sup`, `min_conf`, `min_lift`)")
        s_sup = st.slider("min_sup", 0.02, 0.12, 0.05, 0.01)
        s_conf = st.slider("min_conf", 0.50, 0.90, 0.60, 0.05)
        s_lift = st.slider("Lọc tối thiểu Lift", 1.0, 2.5, 1.5, 0.1)

        tt_m = {1: "TT=Quang", 2: "TT=SuongMay", 3: "TT=MuaTuyet"}
        gio_m = {"Đêm (0–5h)": "Gio=Dem", "Sáng đi làm (6–9h)": "Gio=SangDiLam", "Giữa ngày (10–15h)": "Gio=GiuaNgay",
                 "Chiều đi làm (16–19h)": "Gio=ChieuDiLam", "Tối (20–23h)": "Gio=Toi"}
        ngay_m = {"Ngày làm việc": "Ngay=LamViec", "Cuối tuần": "Ngay=CuoiTuan", "Ngày lễ": "Ngay=Le"}
        nc_m = {"Thấp": "NhuCau=Thap", "Trung bình": "NhuCau=TB", "Cao": "NhuCau=Cao"}
        txs_live = pd.DataFrame({
            "m": "Mua=" + hour["season_name"],
            "t": hour["weathersit_clean"].map(tt_m),
            "nh": hour["muc_nhiet"].astype(str),
            "am": hour["muc_am"].astype(str),
            "g": hour["khung_gio"].map(gio_m),
            "ng": hour["loai_ngay"].map(ngay_m),
            "nc": hour["muc_nhu_cau"].map(nc_m),
        }).values.tolist()

        n_freq, df_r = apriori_live(txs_live, min_sup=s_sup, min_conf=s_conf)
        if len(df_r) > 0:
            df_r = df_r[df_r["Lift"] >= s_lift].sort_values(["Lift", "Kulczynski"], ascending=False)
        st.caption(f"Kết quả trực tiếp: **{n_freq} tập phổ biến** | **{len(df_r)} luật đích** thỏa `Lift ≥ {s_lift}`.")
        st.dataframe(df_r.head(12), height=340, **FULL_W)

    with col_b:
        st.markdown("#### 2. Phân cụm 731 ngày theo 24 giờ – K-Means (Đổi số cụm `k` & chuẩn hóa)")
        k_live = st.slider("Số cụm k", 2, 7, 4, 1)
        norm_mode = st.radio("Phương pháp chuẩn hóa trước khi phân cụm",
                             ["Z-score (Quy mô + Hình dáng)", "Tỉ trọng ngày (Thuần hình dáng 24h)"], horizontal=True)

        X_r = mat24.loc[daily["dteday"]].values.astype(float)
        if norm_mode.startswith("Z-score"):
            X_in = StandardScaler().fit_transform(X_r)
        else:
            X_in = StandardScaler().fit_transform(X_r / np.maximum(X_r.sum(axis=1, keepdims=True), 1.0))

        km_live = KMeans(n_clusters=k_live, n_init=15, random_state=42).fit(X_in)
        sil_live = silhouette_score(X_in, km_live.labels_)
        st.caption(f"Silhouette Score (k={k_live}): **{sil_live:.3f}** | WCSS: **{km_live.inertia_:,.0f}**")

        curves = []
        for cid in range(k_live):
            idx = km_live.labels_ == cid
            wd_pct = daily.loc[idx, "workingday"].mean() * 100
            med_c = np.median(X_r[idx], axis=0)
            for h_i in range(24):
                curves.append({"Giờ": h_i, "Lượt thuê trung vị": med_c[h_i],
                               "Cụm": f"Cụm {cid+1} (n={idx.sum()}, {wd_pct:.0f}% làm việc)"})
        fig_k = px.line(pd.DataFrame(curves), x="Giờ", y="Lượt thuê trung vị", color="Cụm", markers=True,
                        title=f"Đường cong 24 giờ đại diện khi phân thành k = {k_live} cụm")
        fig_k.update_layout(height=340, margin=dict(l=10, r=10, t=42, b=10))
        st.plotly_chart(fig_k, **FULL_W)


# ==================== TAB 4: ĐÁNH GIÁ & KHUYẾN NGHỊ ====================
with tab4:
    st.subheader("📋 Tổng hợp kết quả mô hình (Tập Test theo thời gian: 09–12/2012) & Khuyến nghị D6")
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        st.markdown("**1. Dự đoán số lượt thuê theo giờ (D4b – Regression)**")
        st.dataframe(reg_tbl, hide_index=True, **FULL_W)
        st.markdown("**3. Dự báo chuỗi thời gian cấp ngày (D4c – Time Series)**")
        st.dataframe(ts_tbl, hide_index=True, **FULL_W)
    with c_m2:
        st.markdown("**2. Phân lớp Giờ cao điểm (D4b – Classification, Q75 trên Train)**")
        st.dataframe(cls_tbl, hide_index=True, **FULL_W)
        st.markdown("**4. Bốn Khuyến nghị Hành động Định lượng (D6)**")
        st.markdown("""
        - **Điều phối Ngày làm việc (7–8h & 17–18h):** 4 giờ cao điểm gánh **>40% tổng lượt thuê cả ngày làm việc**. Hoàn tất cấp xe khu dân cư trước 06h30 và khu văn phòng/ga tàu trước 16h00.
        - **Điều phối Cuối tuần / Ngày lễ (10–17h):** Gánh **~70% tổng tải ngày nghỉ**, khách vãng lai tăng gấp ~3 lần. Chuyển trọng tâm điều phối sang khu công viên, bảo tàng, điểm du lịch khi trời quang >20°C.
        - **Khung giờ vàng Bảo dưỡng (00–05h ngày làm việc):** Chỉ chiếm **~2% tổng nhu cầu** (Luật kết hợp Confidence >95%, Lift ~2,9). Dồn bảo trì vào khung này bảo vệ >98% năng lực phục vụ giờ cao điểm.
        - **Ứng phó Thời tiết cực đoan & Bão:** Mưa/tuyết giảm 46% nhu cầu; sự kiện bão (Sandy, Irene) giảm tới 99% → kết hợp cảnh báo cao điểm Random Forest (Recall ~90%) với quy tắc cắt giảm ca trực theo dự báo bão.
        """)
