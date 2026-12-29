"""Antarmuka KBS. Jalankan: streamlit run app.py"""

from datetime import date

import streamlit as st

from kbs_inspeksi import VERIFIKASI, konsultasi, latih_model, prediksi_model

st.set_page_config(page_title="KBS Inspeksi Microwave Link", layout="wide")
model = st.cache_resource(latih_model)()

st.title("KBS Inspeksi Microwave Link")
st.caption("Rekomendasi tindakan hasil inspeksi · Kelompok 7 · Advanced Artificial Intelligence")
kiri, kanan = st.columns([2, 3], gap="large")

with kiri, st.form("inspeksi"):
    st.subheader("Hasil inspeksi")
    status = st.radio("Status stasiun", ["On Air", "Off Air"], horizontal=True)
    keterangan = st.text_input("Keterangan petugas", "sesuai izin")
    habis = st.date_input("Tanggal berakhir ISR", date(2026, 10, 5), format="DD/MM/YYYY")
    inspeksi = st.date_input("Tanggal inspeksi", date(2026, 10, 8), format="DD/MM/YYYY")
    kirim = st.form_submit_button("Proses", type="primary")

with kanan:
    st.subheader("Rekomendasi")
    if not kirim:
        st.info("Isi hasil inspeksi, lalu tekan Proses.")
    elif not keterangan.strip():
        st.warning("Keterangan petugas belum diisi.")
    else:
        sisa = (habis - inspeksi).days
        h = konsultasi(status, keterangan, sisa)
        if h["rekomendasi"] == VERIFIKASI:
            tampil = st.warning
        elif h["rekomendasi"] == "Aman":
            tampil = st.success
        else:
            tampil = st.error
        tampil(f"**{h['rekomendasi']}**")
        kata = [k for daftar in h["kata_kunci"].values() for k in daftar]
        st.markdown(f"**Aturan aktif:** {h['aturan']}  \n"
                    f"**Penjelasan:** {h['penjelasan']}  \n"
                    f"**Sisa masa laku ISR:** {sisa} hari  \n"
                    f"**Fakta:** {', '.join(h['fakta'])}  \n"
                    f"**Kata kunci dikenali:** {', '.join(kata) or '-'}")
        st.divider()
        rf, yakin = prediksi_model(model, status, keterangan, sisa)
        st.markdown(f"**Pembanding Random Forest:** {rf} (keyakinan {yakin:.2f})")
        if h["rekomendasi"] != VERIFIKASI and rf != h["rekomendasi"]:
            st.caption("Hasil model berbeda dari aturan. Rekomendasi mengikuti aturan.")
