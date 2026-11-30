import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Analisis Kimia Farma 2020–2023", layout="wide")
sns.set_theme(style="whitegrid")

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

    fig, ax = plt.subplots(figsize=(10, 5))
    tren.plot(marker="o", ax=ax)
    for kolom in tren.columns:
        for tahun, nilai in tren[kolom].items():
            ax.annotate(
                f"{nilai:.2f} M", (tahun, nilai), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=9,
            )
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Miliar Rupiah")
    ax.set_xticks(tren.index)
    ax.set_ylim(0, tren.max().max() * 1.2)
    ax.legend(loc="center right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------
# Wilayah
# ---------------------------------------------------------------
wilayah = data.groupby("provinsi")["nett_sales"].sum().nlargest(10) / 1e9

with tab_wilayah:
    st.subheader("10 Provinsi dengan Nett Sales Tertinggi")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=wilayah.values, y=wilayah.index, ax=ax)
    ax.bar_label(ax.containers[0], fmt="%.2f M", padding=3)
    ax.set_xlabel("Miliar Rupiah")
    ax.set_ylabel("Provinsi")
    ax.set_xlim(0, wilayah.max() * 1.15)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------
# Kategori produk
# ---------------------------------------------------------------
with tab_kategori:
    st.subheader("Kontribusi Estimasi Nett Profit per Kategori Produk")
    kategori = (
        data.groupby("product_category")["nett_profit"].sum().sort_values(ascending=False)
    )

    col_chart, col_tabel = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(8, 8))
        wedges, _, _ = ax.pie(
            kategori, autopct="%.1f%%", startangle=90, pctdistance=0.8,
            wedgeprops={"width": 0.4},
            colors=sns.color_palette("pastel", len(kategori)),
        )
        ax.legend(wedges, kategori.index, loc="center left", bbox_to_anchor=(1, 0.5))
        st.pyplot(fig)
        plt.close(fig)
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

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(rating, annot=True, fmt=".2f", cmap="YlGnBu", vmin=1, vmax=5, ax=ax)
    ax.set_ylabel("Provinsi")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------
# Musiman
# ---------------------------------------------------------------
with tab_musiman:
    st.subheader("Nett Sales Bulanan (Miliar Rupiah)")
    bulanan = (
        data.pivot_table(index="tahun", columns="bulan", values="nett_sales", aggfunc="sum")
        / 1e9
    )

    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(bulanan, annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Tahun")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------
# Data mentah
# ---------------------------------------------------------------
with tab_data:
    st.subheader("Data Gabungan (100 baris pertama)")
    st.dataframe(data.head(100), width="stretch")
    st.caption(f"Total baris: {len(data):,} | Total kolom: {data.shape[1]}")
