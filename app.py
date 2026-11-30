import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Analisis Kimia Farma 2020–2023", layout="wide")

DATA_DIR = "data"
FILES = {
    "transaksi": "kf_final_transaction.csv",
    "cabang": "kf_kantor_cabang.csv",
    "produk": "kf_product.csv",
}
# Versi ringkas transaksi (lebih kecil dari CSV). Dipakai duluan kalau ada.
PARQUET_TRANSAKSI = "kf_final_transaction.parquet"


# ---------------------------------------------------------------
# 1. Load & Preparation (di-cache supaya nggak diulang tiap klik)
# ---------------------------------------------------------------
def resolve_data_path():
    """Pakai folder data/ di repo kalau ada, kalau nggak fallback ke kagglehub."""
    ada_transaksi = os.path.exists(os.path.join(DATA_DIR, PARQUET_TRANSAKSI)) or os.path.exists(
        os.path.join(DATA_DIR, FILES["transaksi"])
    )
    ada_lainnya = all(
        os.path.exists(os.path.join(DATA_DIR, FILES[k])) for k in ("cabang", "produk")
    )
    if ada_transaksi and ada_lainnya:
        return DATA_DIR
    import kagglehub  # fallback, hanya dipakai kalau CSV tidak ada di repo

    return kagglehub.dataset_download(
        "anggundwilestari/kimia-farma-performance-analysis-2020-2023"
    )


@st.cache_data(show_spinner="Memuat data...")
def load_data():
    path = resolve_data_path()
    file_parquet = os.path.join(path, PARQUET_TRANSAKSI)
    if os.path.exists(file_parquet):
        transaksi = pd.read_parquet(file_parquet)
    else:
        transaksi = pd.read_csv(os.path.join(path, FILES["transaksi"]))
    cabang = pd.read_csv(os.path.join(path, FILES["cabang"]))
    produk = pd.read_csv(os.path.join(path, FILES["produk"]))

    transaksi["date"] = pd.to_datetime(transaksi["date"], format="%m/%d/%Y")

    data = pd.merge(transaksi, cabang, on="branch_id", how="left")
    data = pd.merge(data, produk, on="product_id", how="left")
    data = data.rename(
        columns={
            "price_x": "price",
            "price_y": "price_produk",
            "rating_x": "rating_transaksi",
            "rating_y": "rating_cabang",
        }
    )
    data = data.drop(columns=["price_produk"], errors="ignore")
    data = data.rename(columns={"price": "actual_price"})

    batas = [-np.inf, 50000, 100000, 300000, 500000, np.inf]
    margin = [0.10, 0.15, 0.20, 0.25, 0.30]
    data["persentase_gross_laba"] = pd.cut(
        data["actual_price"], bins=batas, labels=margin
    ).astype(float)
    data["nett_sales"] = data["actual_price"] * (1 - data["discount_percentage"])
    data["nett_profit"] = data["nett_sales"] * data["persentase_gross_laba"]

    data["tahun"] = data["date"].dt.year
    data["bulan"] = data["date"].dt.month
    data["nama_bulan"] = data["date"].dt.month_name()
    data["kuartal"] = data["date"].dt.to_period("Q").astype(str)

    cabang_unik = data.drop_duplicates("branch_id")
    return data, cabang_unik


data_all, _ = load_data()

# ---------------------------------------------------------------
# Filter (sidebar)
# ---------------------------------------------------------------
st.sidebar.header("Filter")

opsi_tahun = [int(t) for t in sorted(data_all["tahun"].unique())]
opsi_provinsi = sorted(data_all["provinsi"].dropna().unique())
opsi_kategori = sorted(data_all["product_category"].dropna().unique())

tahun_pilih = st.sidebar.multiselect("Tahun", opsi_tahun, default=opsi_tahun)
provinsi_pilih = st.sidebar.multiselect("Provinsi", opsi_provinsi, default=opsi_provinsi)
kategori_pilih = st.sidebar.multiselect(
    "Kategori Produk", opsi_kategori, default=opsi_kategori
)

# Filter hanya diterapkan kalau pilihannya lebih sedikit dari semua opsi
data = data_all
if len(tahun_pilih) < len(opsi_tahun):
    data = data[data["tahun"].isin(tahun_pilih)]
if len(provinsi_pilih) < len(opsi_provinsi):
    data = data[data["provinsi"].isin(provinsi_pilih)]
if len(kategori_pilih) < len(opsi_kategori):
    data = data[data["product_category"].isin(kategori_pilih)]

if data.empty:
    st.title("Analisis Performa Bisnis Kimia Farma 2020–2023")
    st.warning("Tidak ada data untuk kombinasi filter ini. Coba longgarkan filter di sidebar.")
    st.stop()

cabang_unik = data.drop_duplicates("branch_id")

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.title("Analisis Performa Bisnis Kimia Farma 2020–2023")
st.caption(
    "Analisis penjualan, keuntungan, performa cabang, dan rating pelanggan "
    "berdasarkan data transaksi Kimia Farma."
)
st.caption(f"Menampilkan {len(data):,} dari {len(data_all):,} transaksi sesuai filter.")

tab_ringkasan, tab_tren, tab_wilayah, tab_kategori, tab_rating, tab_musiman, tab_data = st.tabs(
    ["Ringkasan", "Tren", "Wilayah", "Kategori Produk", "Rating", "Musiman", "Data"]
)

# ---------------------------------------------------------------
# Ringkasan (KPI)
# ---------------------------------------------------------------
total_sales = data["nett_sales"].sum()
total_profit = data["nett_profit"].sum()

with tab_ringkasan:
    with st.expander("Business Understanding", expanded=False):
        st.markdown(
            """
Kimia Farma adalah perusahaan farmasi dengan jaringan cabang di berbagai wilayah
Indonesia. Proyek ini menganalisis performa bisnis periode 2020–2023 menggunakan
data transaksi, kantor cabang, produk, dan inventory.

**Tujuan analisis**
- Mengetahui perkembangan penjualan 2020–2023.
- Menganalisis keuntungan berdasarkan transaksi penjualan.
- Mengetahui performa cabang berdasarkan wilayah dan rating pelanggan.
- Mengidentifikasi kategori produk yang berkontribusi pada keuntungan.
            """
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Transaksi", f"{data['transaction_id'].nunique():,}")
    c2.metric("Total Nett Sales", f"Rp {total_sales:,.0f}")
    c3.metric("Estimasi Total Nett Profit", f"Rp {total_profit:,.0f}")

    c4, c5, c6 = st.columns(3)
    c4.metric("Estimasi Margin Keseluruhan", f"{total_profit / total_sales:.2%}")
    c5.metric("Rata-rata Rating Transaksi", f"{data['rating_transaksi'].mean():.2f}")
    c6.metric("Rata-rata Rating Cabang", f"{cabang_unik['rating_cabang'].mean():.2f}")

# ---------------------------------------------------------------
# Tren tahunan
# ---------------------------------------------------------------
with tab_tren:
    st.subheader("Tren Nett Sales dan Estimasi Nett Profit")
    tren = data.groupby("tahun")[["nett_sales", "nett_profit"]].sum() / 1e9
    tren.columns = ["Nett Sales", "Estimasi Nett Profit"]
    st.dataframe(tren.round(2), width="stretch")

    tren_plot = tren.reset_index().melt(
        id_vars="tahun", var_name="Metrik", value_name="Miliar Rupiah"
    )
    tren_plot["tahun"] = tren_plot["tahun"].astype(str)

    fig = px.line(
        tren_plot, x="tahun", y="Miliar Rupiah", color="Metrik",
        markers=True, text="Miliar Rupiah", template="plotly_white",
    )
    fig.update_traces(
        texttemplate="%{y:.2f} M", textposition="top center",
        hovertemplate="Tahun %{x}<br>%{y:.2f} Miliar Rupiah<extra>%{fullData.name}</extra>",
    )
    fig.update_yaxes(range=[0, tren.max().max() * 1.2])
    fig.update_layout(xaxis_title="Tahun", legend_title_text="", height=450)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# Wilayah
# ---------------------------------------------------------------
wilayah = data.groupby("provinsi")["nett_sales"].sum().nlargest(10) / 1e9

with tab_wilayah:
    st.subheader("10 Provinsi dengan Nett Sales Tertinggi")
    w = wilayah.reset_index()
    w.columns = ["Provinsi", "Miliar Rupiah"]

    fig = px.bar(
        w, x="Miliar Rupiah", y="Provinsi", orientation="h",
        text="Miliar Rupiah", template="plotly_white",
    )
    fig.update_traces(
        texttemplate="%{x:.2f} M", textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:.2f} Miliar Rupiah<extra></extra>",
    )
    fig.update_yaxes(autorange="reversed")  # provinsi terbesar di paling atas
    fig.update_xaxes(range=[0, wilayah.max() * 1.15])
    fig.update_layout(height=500)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# Kategori produk
# ---------------------------------------------------------------
with tab_kategori:
    st.subheader("Kontribusi Estimasi Nett Profit per Kategori Produk")
    kategori = (
        data.groupby("product_category")["nett_profit"].sum().sort_values(ascending=False)
    )
    k = kategori.reset_index()
    k.columns = ["Kategori", "Nett Profit"]

    col_chart, col_tabel = st.columns([2, 1])
    with col_chart:
        fig = px.pie(
            k, names="Kategori", values="Nett Profit", hole=0.5,
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig.update_traces(
            textinfo="percent",
            hovertemplate="%{label}<br>Rp %{value:,.0f}<br>%{percent}<extra></extra>",
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, width="stretch")
    with col_tabel:
        st.markdown("**Nett Profit (Miliar Rupiah)**")
        st.dataframe((kategori / 1e9).round(2).rename("Miliar Rp"), width="stretch")

# ---------------------------------------------------------------
# Rating
# ---------------------------------------------------------------
with tab_rating:
    st.subheader("Rating pada 10 Provinsi dengan Nett Sales Tertinggi")
    rating = pd.DataFrame(
        {
            "Rating Cabang": cabang_unik.groupby("provinsi")["rating_cabang"].mean(),
            "Rating Transaksi": data.groupby("provinsi")["rating_transaksi"].mean(),
        }
    ).loc[wilayah.index]

    fig = px.imshow(
        rating, text_auto=".2f", color_continuous_scale="YlGnBu",
        zmin=1, zmax=5, aspect="auto", labels={"color": "Rating"},
    )
    fig.update_xaxes(side="top")
    fig.update_layout(height=500)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# Musiman
# ---------------------------------------------------------------
with tab_musiman:
    st.subheader("Nett Sales Bulanan (Miliar Rupiah)")
    bulanan = (
        data.pivot_table(index="tahun", columns="bulan", values="nett_sales", aggfunc="sum")
        / 1e9
    )
    bulanan.index = bulanan.index.astype(str)
    bulanan.columns = bulanan.columns.astype(str)

    fig = px.imshow(
        bulanan, text_auto=".2f", color_continuous_scale="Blues", aspect="auto",
        labels={"x": "Bulan", "y": "Tahun", "color": "Miliar Rp"},
    )
    fig.update_layout(height=350)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# Data mentah
# ---------------------------------------------------------------
with tab_data:
    st.subheader("Data Gabungan (100 baris pertama)")
    st.dataframe(data.head(100), width="stretch")
    st.caption(f"Total baris: {len(data):,} | Total kolom: {data.shape[1]}")
