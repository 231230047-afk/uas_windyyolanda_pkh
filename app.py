import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Klaster Wilayah PKH", page_icon="📊", layout="wide")

FILE = Path(__file__).parent / "data pkh uas.csv"
FEATS = ["jumlah_penerima", "jumlah_rw", "jumlah_rt", "rata_per_rw"]
LABEL = {"jumlah_penerima": "Jumlah penerima", "jumlah_rw": "Jumlah RW", "jumlah_rt": "Jumlah RT",
         "rata_per_rw": "Rata-rata per RW", "NMKECAMATAN": "Kecamatan", "NMKELURAHAN": "Kelurahan",
         "nama_cluster": "Klaster"}
WARNA = ["#0F766E", "#E09F1F", "#3B6FD4", "#C2416B", "#7C5CC4", "#4D8B31", "#C65D21", "#64748B"]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
html, body, .stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp button
  {font-family:'Plus Jakarta Sans',sans-serif;}
.block-container {padding-top:3.5rem; max-width:1200px;}
.hero {background:#123C45; border-radius:20px; padding:32px 36px; margin-bottom:18px;}
.hero h1 {color:#fff; font-size:2.1rem; font-weight:800; margin:0; padding:0; line-height:1.25;}
.hero p {color:#CFE3E1; margin:10px 0 0; max-width:640px;}
.angka {display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); background:#fff;
  border:1px solid #E2E8F0; border-radius:14px; margin-bottom:22px;}
.angka div {padding:16px 24px;}
.angka b {display:block; font-size:2rem; font-weight:800; color:#123C45;}
.angka span {color:#64748B; font-size:.9rem;}
.kartu {background:#fff; border:1px solid #E2E8F0; border-top:6px solid; border-radius:12px;
  padding:18px; margin-bottom:14px; min-height:250px;}
.kartu h3 {font-size:1.15rem; margin:0; padding:0;}
.kartu .n {font-size:1.8rem; font-weight:800; margin-top:6px;}
.kartu small {color:#64748B;}
.kartu p {font-size:.85rem; margin:12px 0 0; line-height:1.7;}
[data-testid="stSidebar"] {border-right:1px solid #E2E8F0;}
.stTabs [data-baseweb="tab"] {font-weight:700; padding:10px 6px;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#1E1B4B,#312E81);}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p {color:#fff !important;}
.hero {background:linear-gradient(120deg,#312E81 0%,#7C3AED 50%,#DB2777 100%); padding:44px 40px;
  box-shadow:0 18px 40px -18px #7C3AED;}
.hero h1 {font-size:2.7rem;}
.hero p {color:#F5E9FF;}
.angka {background:none; border:0; gap:14px;}
.angka div {border-radius:16px; color:#fff;}
.angka b, .angka span {color:#fff;}
.angka div:nth-child(1) {background:#4F46E5;} .angka div:nth-child(2) {background:#0F766E;}
.angka div:nth-child(3) {background:#C2416B;} .angka div:nth-child(4) {background:#B45309;}
.sorot {display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px; margin-bottom:20px;}
.sorot div {background:#fff; border-radius:16px; padding:18px 22px; border-left:8px solid #DB2777;}
.sorot strong {display:block; font-size:1.3rem; color:#312E81;}
</style>""", unsafe_allow_html=True)


def ambil_angka(teks, awalan):
    if pd.isna(teks):
        return np.nan
    cocok = re.search(rf"{awalan}\s*0*(\d+)", str(teks), flags=re.I)
    if cocok:
        return int(cocok.group(1))
    angka = re.findall(r"\d+", str(teks))
    return int(angka[-1]) if angka else np.nan


@st.cache_data
def muat_data():
    # Hanya kolom yang diperlukan. Nama, alamat, dan NIK tidak dibaca.
    df = pd.read_csv(FILE, dtype=str, usecols=["NOPESERTA", "RT", "RW", "NMKECAMATAN", "NMKELURAHAN"])
    awal = len(df)
    wilayah = ["NMKECAMATAN", "NMKELURAHAN"]
    for c in wilayah:
        df[c] = df[c].str.strip().str.upper()
    df = df.dropna(subset=wilayah)
    df = df[(df[wilayah] != "").all(axis=1)].copy()
    df["RT_num"] = df["RT"].map(lambda v: ambil_angka(v, "RT"))
    # Seperti di notebook: "RW x" bisa tertulis di dalam kolom RT
    df["RW_num"] = [ambil_angka(rt if re.search(r"RW\s*\d", str(rt), re.I) else rw, "RW")
                    for rt, rw in zip(df["RT"], df["RW"])]
    agg = df.groupby(wilayah).agg(jumlah_penerima=("NOPESERTA", "count"),
                                  jumlah_rw=("RW_num", "nunique"),
                                  jumlah_rt=("RT_num", "nunique")).reset_index()
    agg["rata_per_rw"] = (agg["jumlah_penerima"] / agg["jumlah_rw"].replace(0, np.nan)).fillna(0)
    return agg, awal, len(df)


@st.cache_data
def evaluasi_k(X):
    hasil = []
    for k in range(2, min(8, len(X) - 1) + 1):
        m = KMeans(k, n_init=20, random_state=42).fit(X)
        hasil.append({"K": k, "Inertia": m.inertia_,
                      "Silhouette": silhouette_score(X, m.labels_),
                      "Davies-Bouldin": davies_bouldin_score(X, m.labels_),
                      "Calinski-Harabasz": calinski_harabasz_score(X, m.labels_)})
    return pd.DataFrame(hasil)


def rapikan(fig, tinggi=420):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="#fff", plot_bgcolor="#fff",
                      font=dict(family="Plus Jakarta Sans, sans-serif", color="#16233B"), legend_title_text="")
    st.plotly_chart(fig, theme=None)


if not FILE.is_file():
    st.error(f"File '{FILE.name}' tidak ditemukan. Letakkan di folder yang sama dengan app.py.")
    st.stop()

agg, n_awal, n_valid = muat_data()
X = MinMaxScaler().fit_transform(agg[FEATS])

with st.sidebar:
    st.header("Pengaturan analisis")
    K = st.slider("Jumlah klaster (K)", 2, min(8, len(agg) - 1), 4)
    st.caption("Algoritma K-Means dengan normalisasi Min-Max.")
    st.caption(f"Sumber data: {FILE.name}")

model = KMeans(K, n_init=20, random_state=42).fit(X)
# Klaster 1 = rata-rata penerima paling sedikit
urutan = agg.groupby(model.labels_)["jumlah_penerima"].mean().sort_values().index
agg["cluster"] = pd.Series(model.labels_).map({lama: baru for baru, lama in enumerate(urutan)})
agg["nama_cluster"] = "Klaster " + (agg["cluster"] + 1).astype(str)
nama = [f"Klaster {i + 1}" for i in range(K)]
peta = dict(zip(nama, WARNA))

st.markdown("""<div class="hero"><h1>Pengelompokan Wilayah Penerima PKH</h1>
<p>Pola persebaran penerima Program Keluarga Harapan per kelurahan, dikelompokkan dengan K-Means.</p></div>""",
            unsafe_allow_html=True)
ringkas = [(n_awal, "Data awal"), (n_valid, "Data valid"), (len(agg), "Kelurahan"), (K, "Klaster")]
st.markdown('<div class="angka">' + "".join(
    f"<div><b>{v:,}</b><span>{t}</span></div>".replace(",", ".") for v, t in ringkas) + "</div>",
    unsafe_allow_html=True)

top = agg.loc[agg["jumlah_penerima"].idxmax()]
kec = agg.groupby("NMKECAMATAN")["jumlah_penerima"].sum()
padat = agg.loc[agg["rata_per_rw"].idxmax()]
kartu = [("Kelurahan dengan penerima terbanyak", top["NMKELURAHAN"], f'{top["jumlah_penerima"]} penerima'),
         ("Kecamatan dengan penerima terbanyak", kec.idxmax(), f"{kec.max()} penerima"),
         ("Rata-rata per RW tertinggi", padat["NMKELURAHAN"], f'{padat["rata_per_rw"]:.1f} penerima per RW')]
st.markdown('<div class="sorot">' + "".join(
    f"<div>{a}<strong>{html.escape(str(b).title())}</strong>{c}</div>" for a, b, c in kartu) + "</div>",
    unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Ringkasan", "Penentuan K", "Hasil klaster", "Visualisasi", "Unduh data"])

with tab1:
    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.pie(agg, names="nama_cluster", color="nama_cluster", hole=0.62, color_discrete_map=peta,
                     category_orders={"nama_cluster": nama}, title="Sebaran kelurahan per klaster")
        fig.update_traces(textinfo="value", textfont_size=16)
        rapikan(fig, 360)
    with kanan:
        d = kec.sort_values().reset_index()
        fig = px.bar(d, x="jumlah_penerima", y="NMKECAMATAN", orientation="h", text="jumlah_penerima",
                     labels=LABEL, title="Penerima per kecamatan")
        fig.update_traces(marker_color="#7C3AED", textangle=0)
        fig.update_yaxes(title="", automargin=True)
        fig.update_xaxes(title="", automargin=True)
        rapikan(fig, 360)
    urut = agg.sort_values("jumlah_penerima")
    fig = px.bar(urut, x="jumlah_penerima", y="NMKELURAHAN", color="nama_cluster", orientation="h",
                 color_discrete_map=peta, category_orders={"nama_cluster": nama}, labels=LABEL,
                 text="jumlah_penerima", title="Jumlah penerima per kelurahan")
    fig.update_yaxes(categoryorder="array", categoryarray=urut["NMKELURAHAN"], title="", dtick=1, automargin=True)
    fig.update_traces(textangle=0)
    rapikan(fig, max(450, 24 * len(agg)))
    st.subheader("Tabel ringkasan")
    st.dataframe(agg[["NMKECAMATAN", "NMKELURAHAN"] + FEATS].rename(columns=LABEL).round(2), hide_index=True)

with tab2:
    ev = evaluasi_k(X)
    info = [("Inertia", "Cari titik siku"), ("Silhouette", "Makin tinggi makin baik"),
            ("Davies-Bouldin", "Makin rendah makin baik")]
    for kolom, (m, ket) in zip(st.columns(3), info):
        with kolom:
            fig = px.line(ev, x="K", y=m, markers=True, title=m)
            fig.update_traces(line_color="#7C3AED", marker_size=9)
            fig.add_vline(x=K, line_dash="dot", line_color="#C2416B")
            rapikan(fig, 300)
            st.caption(ket)
    st.dataframe(ev.round(3), hide_index=True)

with tab3:
    st.caption("Klaster diurutkan dari rata-rata penerima paling sedikit. "
               "Klaster bukan label layak atau tidak layak menerima PKH.")
    for awal in range(0, K, 4):
        for kolom, i in zip(st.columns(4), range(awal, min(awal + 4, K))):
            g = agg[agg["cluster"] == i]
            daftar = html.escape(", ".join(g["NMKELURAHAN"].str.title()))
            kolom.markdown(
                f'<div class="kartu" style="border-top-color:{WARNA[i]}"><h3>{nama[i]}</h3>'
                f'<div class="n">{g["jumlah_penerima"].mean():.0f}</div>'
                f'<small>rata-rata penerima, {len(g)} kelurahan</small><p>{daftar}</p></div>',
                unsafe_allow_html=True)
    pilih = st.multiselect("Tampilkan klaster", nama, default=nama)
    st.dataframe(agg[agg["nama_cluster"].isin(pilih)]
                 [["NMKECAMATAN", "NMKELURAHAN", "nama_cluster"] + FEATS]
                 .rename(columns=LABEL).round(2), hide_index=True)

with tab4:
    pca = PCA(2, random_state=42)
    Z = pca.fit_transform(X)
    d = agg.assign(PC1=Z[:, 0], PC2=Z[:, 1])
    fig = px.scatter(d, x="PC1", y="PC2", color="nama_cluster", hover_name="NMKELURAHAN",
                     color_discrete_map=peta, category_orders={"nama_cluster": nama}, labels=LABEL,
                     title=f"Peta klaster (PCA, {pca.explained_variance_ratio_.sum():.0%} variasi data)")
    fig.update_traces(marker=dict(size=14, line=dict(width=1, color="#fff")))
    rapikan(fig, 500)
    profil = pd.DataFrame(X, columns=FEATS).groupby(agg["cluster"]).mean()
    fig = go.Figure(go.Heatmap(z=profil.values, x=[LABEL[f] for f in FEATS], y=nama, zmin=0, zmax=1,
                               colorscale="Teal", texttemplate="%{z:.2f}"))
    fig.update_layout(title="Profil rata-rata tiap klaster (skala 0 sampai 1)")
    fig.update_yaxes(autorange="reversed")
    rapikan(fig, 120 + 55 * K)

with tab5:
    st.write("Berkas hasil hanya berisi data per kelurahan, tanpa identitas pribadi.")
    st.download_button("Unduh hasil klaster (CSV)",
                       agg.drop(columns="cluster").to_csv(index=False).encode("utf-8-sig"),
                       "hasil_cluster_kmeans.csv", "text/csv", type="primary")
