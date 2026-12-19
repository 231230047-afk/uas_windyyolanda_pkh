
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

st.set_page_config(
    page_title="Analisis Pengelompokan Wilayah PKH",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data pkh uas.csv"

REQUIRED_COLUMNS = [
    "NOPESERTA", "RT", "RW",
    "NMKECAMATAN", "NMKELURAHAN"
]

FEATURES = [
    "jumlah_penerima",
    "jumlah_rw",
    "jumlah_rt",
    "rata_per_rw"
]


def ambil_angka(nilai):
    if pd.isna(nilai):
        return np.nan

    angka = re.findall(r"\d+", str(nilai))
    return int(angka[-1]) if angka else np.nan


def proses_data(raw):
    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in raw.columns
    ]

    if missing:
        raise ValueError(
            "Kolom tidak ditemukan: " + ", ".join(missing)
        )

    df = raw.copy()

    for col in ["NMKECAMATAN", "NMKELURAHAN"]:
        df[col] = (
            df[col].astype("string")
            .str.strip()
            .str.upper()
        )

    df = df.dropna(
        subset=["NMKECAMATAN", "NMKELURAHAN"]
    )

    df = df[
        (df["NMKECAMATAN"] != "")
        & (df["NMKELURAHAN"] != "")
    ].copy()

    if df.empty:
        raise ValueError("Data wilayah tidak ditemukan.")

    df["RT_num"] = df["RT"].apply(ambil_angka)
    df["RW_num"] = df["RW"].apply(ambil_angka)

    agg = (
        df.groupby(
            ["NMKECAMATAN", "NMKELURAHAN"]
        )
        .agg(
            jumlah_penerima=("NOPESERTA", "count"),
            jumlah_rw=("RW_num", "nunique"),
            jumlah_rt=("RT_num", "nunique")
        )
        .reset_index()
    )

    agg["rata_per_rw"] = np.where(
        agg["jumlah_rw"] > 0,
        agg["jumlah_penerima"] / agg["jumlah_rw"],
        0
    )

    agg[FEATURES] = (
        agg[FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    return df, agg


def main():

    st.title(
        "📊 Analisis Pengelompokan Wilayah Penerima PKH"
    )

    st.caption(
        "Pengelompokan wilayah penerima Program Keluarga Harapan "
        "menggunakan algoritma K-Means."
    )

    with st.sidebar:
        st.header("Pengaturan Analisis")
        st.success("Dataset dimuat otomatis")
        st.write("Nama file: data pkh uas.csv")

        st.markdown("---")
        st.write("**Algoritma: K-Means**")
        st.write("**Normalisasi: Min-Max Scaler**")

    if not DATA_FILE.exists():
        st.error(
            "File data pkh uas.csv tidak ditemukan. "
            "Letakkan CSV satu folder dengan app.py."
        )
        return

    try:
        raw = pd.read_csv(
            DATA_FILE,
            dtype=str,
            low_memory=False
        )

        df, agg = proses_data(raw)

    except Exception as e:
        st.error(f"Gagal membaca dataset: {e}")
        return

    if len(agg) < 3:
        st.error(
            "Data wilayah minimal harus 3 "
            "agar analisis K-Means dapat dilakukan."
        )
        return

    with st.sidebar:
        max_k = min(8, len(agg) - 1)

        k = st.slider(
            "Jumlah Klaster (K)",
            min_value=2,
            max_value=max_k,
            value=min(4, max_k)
        )

    scaler = MinMaxScaler()
    X = scaler.fit_transform(agg[FEATURES])

    model = KMeans(
        n_clusters=k,
        n_init=20,
        random_state=42
    )

    labels = model.fit_predict(X)

    urutan = (
        agg.assign(label_asli=labels)
        .groupby("label_asli")["jumlah_penerima"]
        .mean()
        .sort_values()
        .index.tolist()
    )

    mapping = {
        old: new for new, old in enumerate(urutan)
    }

    agg["cluster"] = [
        mapping[label] for label in labels
    ]

    agg["nama_cluster"] = (
        agg["cluster"].apply(
            lambda x: f"Klaster {x + 1}"
        )
    )

    if 1 < len(np.unique(labels)) < len(agg):
        sil = silhouette_score(X, labels)
        dbi = davies_bouldin_score(X, labels)
        ch = calinski_harabasz_score(X, labels)
    else:
        sil, dbi, ch = np.nan, np.nan, np.nan

    st.success(
        "Dataset berhasil diproses dan K-Means selesai."
    )

    # RINGKASAN
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Jumlah Data Awal", f"{len(raw):,}")
    c2.metric("Data Valid", f"{len(df):,}")
    c3.metric("Jumlah Wilayah", f"{len(agg):,}")
    c4.metric("Jumlah Klaster", k)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Ringkasan",
        "Penentuan K",
        "Hasil Klaster",
        "Visualisasi",
        "Unduh Data"
    ])

    # TAB 1
    with tab1:
        st.subheader("Ringkasan Dataset")

        st.dataframe(
            agg[
                ["NMKECAMATAN", "NMKELURAHAN"]
                + FEATURES
            ],
            use_container_width=True
        )

        st.subheader("Jumlah Penerima per Kecamatan")

        data_kecamatan = (
            df.groupby("NMKECAMATAN")
            .size()
            .sort_values()
        )

        fig, ax = plt.subplots(
            figsize=(9, max(3, len(data_kecamatan) * 0.35))
        )

        data_kecamatan.plot(
            kind="barh",
            ax=ax
        )

        ax.set_xlabel("Jumlah Penerima")
        ax.set_ylabel("Kecamatan")
        ax.set_title("Jumlah Penerima PKH per Kecamatan")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # TAB 2
    with tab2:
        st.subheader("Evaluasi Jumlah Klaster")

        hasil_evaluasi = []

        for kandidat in range(2, max_k + 1):

            km = KMeans(
                n_clusters=kandidat,
                n_init=20,
                random_state=42
            )

            prediksi = km.fit_predict(X)

            if 1 < len(np.unique(prediksi)) < len(agg):

                hasil_evaluasi.append({
                    "K": kandidat,
                    "Inertia": km.inertia_,
                    "Silhouette": silhouette_score(
                        X, prediksi
                    ),
                    "Davies-Bouldin": davies_bouldin_score(
                        X, prediksi
                    ),
                    "Calinski-Harabasz": calinski_harabasz_score(
                        X, prediksi
                    )
                })

        evaluasi = pd.DataFrame(hasil_evaluasi)

        if not evaluasi.empty:

            st.dataframe(
                evaluasi.round(4),
                use_container_width=True
            )

            fig, axes = plt.subplots(
                1, 3, figsize=(15, 4)
            )

            kolom = [
                ("Inertia", "Metode Elbow"),
                ("Silhouette", "Silhouette Score"),
                ("Davies-Bouldin", "Davies-Bouldin Index")
            ]

            for ax, (nama, judul) in zip(axes, kolom):
                ax.plot(
                    evaluasi["K"],
                    evaluasi[nama],
                    marker="o"
                )

                ax.set_title(judul)
                ax.set_xlabel("Jumlah Klaster")
                ax.set_ylabel(nama)
                ax.grid(alpha=0.3)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        else:
            st.warning(
                "Metrik evaluasi tidak dapat dihitung."
            )

        st.info(f"Jumlah K yang digunakan: {k}")

    # TAB 3
    with tab3:
        st.subheader("Hasil Pengelompokan Wilayah")

        st.dataframe(
            agg.sort_values(
                ["cluster", "jumlah_penerima"]
            ),
            use_container_width=True
        )

        st.subheader("Profil Setiap Klaster")

        profil = (
            agg.groupby("nama_cluster")[FEATURES]
            .mean()
            .round(2)
        )

        profil["jumlah_kelurahan"] = (
            agg.groupby("nama_cluster").size()
        )

        st.dataframe(
            profil,
            use_container_width=True
        )

        st.subheader("Interpretasi Klaster")

        for nama, grup in agg.groupby("nama_cluster"):

            rata = grup["jumlah_penerima"].mean()

            st.write(
                f"**{nama}:** terdiri dari {len(grup)} wilayah "
                f"dengan rata-rata {rata:.2f} penerima."
            )

        st.caption(
            "Interpretasi berdasarkan jumlah penerima "
            "dan karakteristik wilayah, bukan penetapan kelayakan PKH."
        )

    # TAB 4
    with tab4:
        st.subheader("Visualisasi Klaster dengan PCA")

        pca = PCA(n_components=2)
        Z = pca.fit_transform(X)

        fig, ax = plt.subplots(figsize=(9, 6))

        for cluster_id in sorted(agg["cluster"].unique()):

            mask = agg["cluster"].to_numpy() == cluster_id

            ax.scatter(
                Z[mask, 0],
                Z[mask, 1],
                s=80,
                label=f"Klaster {cluster_id + 1}"
            )

        ax.set_xlabel("Komponen Utama 1")
        ax.set_ylabel("Komponen Utama 2")
        ax.set_title("Hasil Pengelompokan Wilayah PKH")
        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Metrik Evaluasi K-Means")

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Silhouette Score",
            "—" if np.isnan(sil) else f"{sil:.4f}"
        )

        m2.metric(
            "Davies-Bouldin",
            "—" if np.isnan(dbi) else f"{dbi:.4f}"
        )

        m3.metric(
            "Calinski-Harabasz",
            "—" if np.isnan(ch) else f"{ch:.4f}"
        )

        st.subheader("Jumlah Penerima per Kelurahan")

        plot_data = agg.sort_values("jumlah_penerima")

        fig, ax = plt.subplots(
            figsize=(10, max(4, len(plot_data) * 0.3))
        )

        ax.barh(
            plot_data["NMKELURAHAN"],
            plot_data["jumlah_penerima"]
        )

        ax.set_xlabel("Jumlah Penerima PKH")
        ax.set_title("Jumlah Penerima per Kelurahan")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # TAB 5
    with tab5:
        st.subheader("Unduh Hasil Analisis")

        hasil = agg.copy()

        st.download_button(
            "⬇️ Unduh Hasil Klaster CSV",
            data=hasil.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="hasil_cluster_kmeans.csv",
            mime="text/csv"
        )

        normalisasi = pd.DataFrame(
            X,
            columns=FEATURES
        )

        normalisasi = pd.concat(
            [
                agg[
                    ["NMKECAMATAN", "NMKELURAHAN"]
                ].reset_index(drop=True),
                normalisasi
            ],
            axis=1
        )

        st.download_button(
            "⬇️ Unduh Data Normalisasi CSV",
            data=normalisasi.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="hasil_normalisasi.csv",
            mime="text/csv"
        )

    st.warning(
        "Hasil klaster menunjukkan pola kemiripan wilayah "
        "berdasarkan data penerima PKH. Hasil ini bukan "
        "penentuan warga layak atau tidak layak menerima bantuan."
    )


if __name__ == "__main__":
    main()
