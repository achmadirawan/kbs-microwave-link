"""
Knowledge-Based System Rekomendasi Tindakan Inspeksi Microwave Link
Tugas 4 Advanced Artificial Intelligence - Kelompok 7

Basis pengetahuan : aturan R1-R6 (Tugas 1) dan kamus kata kunci KETERANGAN
Mesin inferensi   : forward chaining, aturan dicek berurutan
Model terbaik     : Random Forest Skenario 2 (Tugas 3) sebagai pembanding

Contoh konsultasi : python kbs_inspeksi.py
"""

import re
import warnings
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

INPUT_FILE = Path(__file__).with_name("data_latih.csv")
FITUR = ["KETERANGAN", "STATUS_INSPEKSI", "SISA_HARI"]
VERIFIKASI = "Perlu Verifikasi Petugas"

# ==========================================
# 1. BASIS PENGETAHUAN
# ==========================================
# Kamus kata kunci: kata pada KETERANGAN -> fakta
KAMUS = {
    "tidak_digunakan": ["fo", "fiber", "optik", "migrasi", "tidak digunakan", "sudah off", "sdh off"],
    "kendala_teknis": ["backup", "maintenance", "perbaikan", "perangkat", "rusak"],
    "tidak_sesuai_parameter": ["tidak sesuai", "lebar", "melebar", "lebih"],
    "sesuai_izin": ["sesuai izin"],
}

# Aturan: (kode, syarat, rekomendasi, penjelasan)
ATURAN = [
    ("R1", {"on_air", "izin_habis"}, "Denda Frekuensi Tidak Berizin",
     "Stasiun masih memancar padahal ISR sudah habis masa lakunya."),
    ("R2", {"on_air", "tidak_sesuai_parameter"}, "Denda Tidak Sesuai Parameter",
     "Stasiun memancar dengan parameter yang berbeda dari izin."),
    ("R3", {"on_air", "sesuai_izin", "izin_hampir_habis"}, "SP Jatuh Tempo",
     "Stasiun sesuai izin, tetapi masa laku ISR tersisa 30 hari atau kurang."),
    ("R4", {"on_air", "sesuai_izin", "izin_berlaku"}, "Aman",
     "Stasiun sesuai izin dan ISR masih berlaku lebih dari 30 hari."),
    ("R5", {"off_air", "tidak_digunakan"}, "Himbauan Penonaktifan ISR",
     "Link sudah tidak digunakan, ISR perlu dinonaktifkan agar frekuensi dapat dialokasikan kembali."),
    ("R6", {"off_air", "kendala_teknis"}, "Kendala Teknis",
     "Link berhenti memancar sementara karena kendala teknis."),
]


# ==========================================
# 2. MEMORI KERJA (FAKTA)
# ==========================================
def buat_fakta(status, keterangan, sisa_hari):
    """Mengubah hasil inspeksi menjadi himpunan fakta dan kata kunci yang cocok."""
    status = status.strip().lower()
    if status not in ("on air", "off air"):
        raise ValueError("Status harus 'on air' atau 'off air'")
    teks = " ".join(keterangan.lower().split())
    fakta = {status.replace(" ", "_")}
    if sisa_hari < 0:
        fakta.add("izin_habis")
    elif sisa_hari <= 30:
        fakta.add("izin_hampir_habis")
    else:
        fakta.add("izin_berlaku")

    kata = {}
    for nama, daftar in KAMUS.items():
        cocok = [k for k in daftar if re.search(rf"\b{re.escape(k)}\b", teks)]
        if cocok:
            kata[nama] = cocok
    # "tidak sesuai izin" juga memuat frasa "sesuai izin", jadi pelanggaran didahulukan
    if "tidak_sesuai_parameter" in kata:
        kata.pop("sesuai_izin", None)
    return fakta | set(kata), kata


# ==========================================
# 3. MESIN INFERENSI DAN FASILITAS PENJELASAN
# ==========================================
def konsultasi(status, keterangan, sisa_hari):
    """Forward chaining: aturan pertama yang syaratnya terpenuhi menentukan rekomendasi."""
    fakta, kata = buat_fakta(status, keterangan, sisa_hari)
    hasil = {"fakta": sorted(fakta), "kata_kunci": kata, "aturan": "-", "rekomendasi": VERIFIKASI}
    if {"off_air", "tidak_digunakan", "kendala_teknis"} <= fakta:
        hasil["penjelasan"] = ("Keterangan memuat tanda tidak digunakan sekaligus kendala teknis, "
                               "sehingga petugas perlu memastikan kondisinya.")
        return hasil
    for kode, syarat, rekomendasi, penjelasan in ATURAN:
        if syarat <= fakta:
            hasil.update(aturan=kode, rekomendasi=rekomendasi, penjelasan=penjelasan)
            return hasil
    hasil["penjelasan"] = "Keterangan belum dikenal basis pengetahuan untuk status ini."
    return hasil


# ==========================================
# 4. MODEL TERBAIK TUGAS 3 (RANDOM FOREST SKENARIO 2)
# ==========================================
def buat_model():
    praproses = ColumnTransformer([
        ("teks", CountVectorizer(binary=True), "KETERANGAN"),
        ("kategori", OneHotEncoder(handle_unknown="ignore"), ["STATUS_INSPEKSI"]),
        ("numerik", "passthrough", ["SISA_HARI"]),
    ])
    return Pipeline([("praproses", praproses),
                     ("model", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                      random_state=42))])


def latih_model(file=INPUT_FILE):
    """Melatih ulang model dengan data latih yang sama seperti Tugas 3."""
    df = pd.read_csv(file)
    latih, _ = train_test_split(df, test_size=0.2, stratify=df["LABEL"], random_state=42)
    return buat_model().fit(latih[FITUR], latih["LABEL"])


def prediksi_model(model, status, keterangan, sisa_hari):
    x = pd.DataFrame([[keterangan.lower(), status.lower(), sisa_hari]], columns=FITUR)
    return model.predict(x)[0], model.predict_proba(x).max()


if __name__ == "__main__":
    model = latih_model()
    contoh = [
        ("on air", "sesuai izin", -3),
        ("off air", "sdh migrasi ke fiber", 400),
        ("on air", "bw lebar", -10),
        ("off air", "listrik padam", 200),
    ]
    for status, ket, sisa in contoh:
        h = konsultasi(status, ket, sisa)
        rf, yakin = prediksi_model(model, status, ket, sisa)
        print(f"\nHasil inspeksi : {status} | {ket} | sisa {sisa} hari")
        print(f"Fakta          : {', '.join(h['fakta'])}")
        print(f"Aturan aktif   : {h['aturan']}")
        print(f"Rekomendasi    : {h['rekomendasi']}")
        print(f"Penjelasan     : {h['penjelasan']}")
        print(f"Random Forest  : {rf} (keyakinan {yakin:.2f})")
