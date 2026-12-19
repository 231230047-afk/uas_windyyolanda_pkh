import re
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
)

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Analisis Pengelompokan Wilayah Penerima PKH",
    page_icon="📊",
    layout="wide",
)

FEATURES = ["jumlah_penerima", "jumlah_rw", "jumlah_rt", "rata_per_rw"]
REQUIRED_COLUMNS = ["NOPESERTA", "RT", "RW", "NMKECAMATAN", "NMKELURAHAN"]
RANDOM_STATE = 42


def ambil_angka(nilai):
    if pd.isna(nilai):
        return np.nan
    hasil = re.findall(r"\d+", str(nilai))
    return int(hasil[-1]) if hasil else np.nan


def parse_rt_rw(row):
    rt_text = str(row["RT"]) if pd.notna(row["RT"]) else ""
    rw_text = str(row["RW"]) if pd.notna(row["RW"]) else ""

    m_rt = re.search(r"RT\s*0*(\d+)", rt_text, flags=re.I)
    m_rw = re.search(r"RW\s*0*(\d+)", rt_text, flags=re.I)

    rt_value = int(m_rt.group(1)) if m_rt else ambil_angka(row["RT"])
    rw_value = int(m_rw.group(1)) if m_rw else ambil_angka(row["RW"])
    return pd.Series({"RT_num": rt_value, "RW_num": rw_value})


@st.cache_data
def load_data(file):
    return pd.read_csv(file, dtype=str, low_memory=False)


def proses_data(raw):
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + ". Pastikan nama kolom CSV sesuai dengan dataset notebook."
        )

    df = raw.copy()
    for col in ["NMKECAMATAN", "NMKELURAHAN"]:
        df[col] = df[col].astype("string").str.strip().str.upper()

    df = df.dropna(subset=["NMKECAMATAN", "NMKELURAHAN"]).copy()
    df = df[
        (df["NMKECAMATAN"].str.strip() != "")
        & (df["NMKELURAHAN"].str.strip() != "")
    ].copy()

    if df.empty:
        raise ValueError("Tidak ada baris dengan informasi kecamatan dan kelurahan.")

    df[["RT_num", "RW_num"]] = df.apply(parse_rt_rw, axis=1)

    agg = (
        df.groupby(["NMKECAMATAN", "NMKELURAHAN"], dropna=False)
        .agg(
            jumlah_penerima=("NOPESERTA", "count"),
            jumlah_rw=("RW_num", "nunique"),
            jumlah_rt=("RT_num", "nunique"),
        )
        .reset_index()
    )

    agg["rata_per_rw"] = np.where(
        agg["jumlah_rw"] > 0,
        agg["jumlah_penerima"] / agg["jumlah_rw"],
        0,
    )
    agg[FEATURES] = (
        agg[FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )
    return df, agg


def main():
    st.title("📊 Analisis Pengelompokan Wilayah Penerima PKH")
    st.caption(
        "Pengelompokan karakteristik wilayah menggunakan algoritma K-Means. "
        "Klaster menggambarkan pola data, bukan penentuan kelayakan penerima."
    )

    with st.sidebar:
        st.header("Pengaturan Analisis")
        uploaded = st.file_uploader("Unggah dataset PKH (CSV)", type=["csv"])
        st.markdown("---")
        st.write("**Kolom wajib pada dataset:**")
        for col in REQUIRED_COLUMNS:
            st.code(col, language=None)

    if uploaded is None:
        st.info("Silakan unggah file CSV PKH melalui panel sebelah kiri untuk memulai analisis.")
        st.markdown(
            """
            **Alur aplikasi**
            1. Membaca dan memvalidasi dataset.
            2. Membersihkan informasi kecamatan dan kelurahan.
            3. Mengubah data RT dan RW menjadi angka.
            4. Menghitung jumlah penerima, RW, RT, dan rata-rata penerima per RW.
            5. Melakukan normalisasi Min-Max.
            6. Menentukan jumlah klaster dan menjalankan K-Means.
            7. Menampilkan evaluasi, visualisasi, serta hasil yang dapat diunduh.
            """
        )
        return

    try:
        raw = load_data(uploaded)
        df, agg = proses_data(raw)
    except Exception as e:
        st.error(f"Gagal memproses dataset: {e}")
        return

    if len(agg) < 3:
        st.error(
            "Jumlah kelurahan hasil agregasi kurang dari 3. "
            "K-Means dan evaluasi beberapa klaster membutuhkan lebih banyak wilayah."
        )
        return

    max_k = min(8, len(agg) - 1)
    with st.sidebar:
        k = st.slider("Jumlah klaster (K)", min_value=2, max_value=max_k, value=min(4, max_k))
        st.caption("Nilai awal K adalah 4, tetapi sebaiknya ditinjau melalui Elbow dan Silhouette.")

    scaler = MinMaxScaler()
    X = scaler.fit_transform(agg[FEATURES])

    model = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
    raw_labels = model.fit_predict(X)

    # Penomoran klaster diurutkan berdasarkan rata-rata jumlah penerima.
    urutan = (
        agg.assign(cluster_raw=raw_labels)
        .groupby("cluster_raw")["jumlah_penerima"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    mapping = {old: new for new, old in enumerate(urutan)}
    agg["cluster"] = pd.Series(raw_labels, index=agg.index).map(mapping).astype(int)
    agg["nama_cluster"] = agg["cluster"].map(
        {i: f"Klaster {i + 1}" for i in range(k)}
    )

    if len(np.unique(raw_labels)) > 1:
        sil = silhouette_score(X, raw_labels)
        dbi = davies_bouldin_score(X, raw_labels)
        ch = calinski_harabasz_score(X, raw_labels)
        agg["silhouette_individu"] = silhouette_samples(X, raw_labels)
    else:
        sil, dbi, ch = np.nan, np.nan, np.nan
        agg["silhouette_individu"] = np.nan

    st.success("Dataset berhasil diproses dan pengelompokan K-Means selesai.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah data awal", f"{len(raw):,}")
    c2.metric("Data setelah validasi", f"{len(df):,}")
    c3.metric("Jumlah wilayah", f"{len(agg):,}")
    c4.metric("Jumlah klaster", k)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Ringkasan", "Penentuan K", "Hasil Klaster", "Visualisasi", "Unduh Data"]
    )

    with tab1:
        st.subheader("Ringkasan Dataset")
        st.write(
            "Data penerima diringkas berdasarkan kombinasi kecamatan dan kelurahan. "
            "Identitas pribadi tidak digunakan sebagai fitur pengelompokan."
        )
        st.dataframe(agg[["NMKECAMATAN", "NMKELURAHAN"] + FEATURES], use_container_width=True)
        st.subheader("Jumlah Penerima per Kecamatan")
        by_district = (
            df.groupby("NMKECAMATAN")
            .size()
            .sort_values()
            .rename("jumlah_penerima")
        )
        fig, ax = plt.subplots(figsize=(9, max(3, len(by_district) * 0.35)))
        by_district.plot(kind="barh", ax=ax)
        ax.set_xlabel("Jumlah penerima")
        ax.set_ylabel("Kecamatan")
        ax.set_title("Jumlah Penerima PKH per Kecamatan")
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        st.subheader("Evaluasi Kandidat Jumlah Klaster")
        rows = []
        for candidate_k in range(2, max_k + 1):
            candidate = KMeans(
                n_clusters=candidate_k, n_init=20, random_state=RANDOM_STATE
            )
            labels = candidate.fit_predict(X)
            if len(np.unique(labels)) > 1:
                rows.append({
                    "K": candidate_k,
                    "Inertia": candidate.inertia_,
                    "Silhouette": silhouette_score(X, labels),
                    "Davies-Bouldin": davies_bouldin_score(X, labels),
                    "Calinski-Harabasz": calinski_harabasz_score(X, labels),
                })
        ev = pd.DataFrame(rows)
        st.dataframe(ev.round(4), use_container_width=True)
        if not ev.empty:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for ax, col, title in zip(
                axes,
                ["Inertia", "Silhouette", "Davies-Bouldin"],
                ["Metode Elbow", "Silhouette Score", "Davies-Bouldin Index"],
            ):
                ax.plot(ev["K"], ev[col], marker="o")
                ax.set_title(title)
                ax.set_xlabel("Jumlah klaster (K)")
                ax.set_ylabel(col)
                ax.grid(alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)
        st.metric("K yang digunakan", k)
        st.caption(
            "Pilih K dengan mempertimbangkan grafik Elbow dan metrik evaluasi, "
            "bukan hanya karena nilai awal aplikasi."
        )

    with tab3:
        st.subheader("Hasil Pengelompokan Wilayah")
        st.dataframe(
            agg[
                ["NMKECAMATAN", "NMKELURAHAN"] + FEATURES
                + ["cluster", "nama_cluster", "silhouette_individu"]
            ].sort_values(["cluster", "jumlah_penerima"]),
            use_container_width=True,
        )
        st.subheader("Profil Rata-rata Setiap Klaster")
        profil = agg.groupby("nama_cluster")[FEATURES].mean().round(2)
        profil["jumlah_kelurahan"] = agg.groupby("nama_cluster").size()
        st.dataframe(profil, use_container_width=True)
        for cluster_name, group in agg.groupby("nama_cluster"):
            with st.expander(f"{cluster_name} — {len(group)} wilayah"):
                st.write(
                    ", ".join(group["NMKELURAHAN"].astype(str).str.title().tolist())
                )

    with tab4:
        st.subheader("Visualisasi Klaster dengan PCA")
        if len(agg) >= 2:
            pca = PCA(n_components=2, random_state=RANDOM_STATE)
            Z = pca.fit_transform(X)
            fig, ax = plt.subplots(figsize=(9, 6))
            for cluster_id in range(k):
                mask = agg["cluster"].to_numpy() == cluster_id
                ax.scatter(
                    Z[mask, 0], Z[mask, 1], s=75,
                    label=f"Klaster {cluster_id + 1} ({mask.sum()} wilayah)"
                )
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
            ax.set_title("Visualisasi Klaster K-Means dengan PCA")
            ax.legend()
            ax.grid(alpha=0.2)
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Jumlah Penerima per Kelurahan")
        plot_data = agg.sort_values("jumlah_penerima")
        fig, ax = plt.subplots(figsize=(10, max(4, len(plot_data) * 0.3)))
        ax.barh(
            plot_data["NMKELURAHAN"].astype(str).str.title(),
            plot_data["jumlah_penerima"],
        )
        ax.set_xlabel("Jumlah penerima PKH")
        ax.set_title("Jumlah Penerima PKH per Kelurahan")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Metrik Evaluasi")
        m1, m2, m3 = st.columns(3)
        m1.metric("Silhouette Score", "—" if np.isnan(sil) else f"{sil:.4f}")
        m2.metric("Davies-Bouldin Index", "—" if np.isnan(dbi) else f"{dbi:.4f}")
        m3.metric("Calinski-Harabasz", "—" if np.isnan(ch) else f"{ch:.4f}")
        st.caption(
            "Secara umum, Silhouette lebih tinggi dan Davies-Bouldin lebih rendah "
            "menunjukkan pemisahan klaster yang lebih baik. Interpretasikan bersama konteks data."
        )

    with tab5:
        st.subheader("Unduh Hasil Analisis")
        hasil = agg[
            [
                "NMKECAMATAN", "NMKELURAHAN",
                "jumlah_penerima", "jumlah_rw", "jumlah_rt", "rata_per_rw",
                "cluster", "nama_cluster", "silhouette_individu",
            ]
        ].copy()
        csv = hasil.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Unduh hasil_cluster_kmeans.csv",
            data=csv,
            file_name="hasil_cluster_kmeans.csv",
            mime="text/csv",
        )

        scaled = pd.DataFrame(X, columns=FEATURES)
        normalisasi = pd.concat(
            [agg[["NMKECAMATAN", "NMKELURAHAN"]].reset_index(drop=True), scaled],
            axis=1,
        )
        st.download_button(
            "⬇️ Unduh hasil_normalisasi.csv",
            data=normalisasi.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_normalisasi.csv",
            mime="text/csv",
        )

    st.warning(
        "Catatan: hasil klaster menunjukkan kemiripan pola jumlah penerima dan "
        "karakteristik wilayah. Hasil ini bukan penetapan warga layak atau tidak layak "
        "menerima bantuan PKH."
    )


if __name__ == "__main__":
    main()
