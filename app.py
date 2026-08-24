import glob
import re
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 1. Konfigurasi Halaman Web
st.set_page_config(
    page_title="Dashboard Analisis Sentimen Karawang",
    page_icon="📊",
    layout="wide",
)

st.title("Dashboard Analisis Sentimen Karawang")
st.markdown("---")


# 2. Load Model AI
@st.cache_resource
def load_model():
  PRE_TRAINED_MODEL_NAME = "mdhugol/indonesia-bert-sentiment-classification"
  tokenizer = AutoTokenizer.from_pretrained(PRE_TRAINED_MODEL_NAME)
  model = AutoModelForSequenceClassification.from_pretrained(
      PRE_TRAINED_MODEL_NAME
  )
  return tokenizer, model


tokenizer, model = load_model()


def bersihkan_teks(teks):
  teks = str(teks).lower()
  teks = re.sub(r"http\S+|www\S+|https\S+", "", teks, flags=re.MULTILINE)
  teks = re.sub(r"#\w+", "", teks)
  teks = re.sub(r"@\w+", "", teks)
  teks = re.sub(r"[^a-zA-Z0-9\s]", "", teks)
  return teks.strip()


label_mapping = {0: "positive", 1: "neutral", 2: "negative"}


def prediksi_sentimen(teks):
  teks_bersih = bersihkan_teks(teks)
  if not teks_bersih or len(teks_bersih) < 3:
    return "neutral"
  try:
    inputs = tokenizer(
        teks_bersih,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )
    with torch.no_grad():
      outputs = model(**inputs)
      probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
      label_id = torch.argmax(probs, dim=-1).item()
      return label_mapping.get(label_id, "neutral")
  except:
    return "neutral"


# 3. Baca Data CSV
files = glob.glob("*.csv")
if files:
  df = pd.read_csv(files[0])

  # Deteksi Kolom Teks & Username
  kolom_teks = next(
      (
          col
          for col in [
              "caption",
              "text",
              "fullText",
              "description",
              "commentText",
          ]
          if col in df.columns
      ),
      df.columns[0],
  )
  kolom_user = next(
      (
          col
          for col in [
              "ownerUsername",
              "username",
              "user",
              "owner",
              "profileName",
          ]
          if col in df.columns
      ),
      None,
  )

  # Olah Data Sentimen
  if "Sentimen" not in df.columns:
    df["clean_text"] = df[kolom_teks].apply(bersihkan_teks)
    with st.spinner("AI sedang memproses hasil analisis sentimen..."):
      df["Sentimen"] = df[kolom_teks].apply(prediksi_sentimen)

  # Hitung Ringkasan Data
  total_data = len(df)
  pos = len(df[df["Sentimen"] == "positive"])
  neu = len(df[df["Sentimen"] == "neutral"])
  neg = len(df[df["Sentimen"] == "negative"])

  # --- RINGKASAN DATA ---
  st.subheader("Informasi Hasil Analisis")
  col1, col2, col3, col4 = st.columns(4)
  col1.metric("Total Data", f"{total_data} postingan")
  col2.metric("Positif", f"{pos} ({pos/total_data*100:.1f}%)")
  col3.metric("Netral", f"{neu} ({neu/total_data*100:.1f}%)")
  col4.metric("Negatif", f"{neg} ({neg/total_data*100:.1f}%)")

  st.markdown("---")

  # --- GRAFIK & TOPIK ---
  col_grafik, col_topik = st.columns([1.2, 1])
  with col_grafik:
    st.subheader("Sentimen Masyarakat terhadap Karawang")
    fig = px.pie(
        df,
        names="Sentimen",
        color="Sentimen",
        color_discrete_map={
            "positive": "#2ecc71",
            "neutral": "#e0e0e0",
            "negative": "#e74c3c",
        },
        hole=0.4,
    )
    st.plotly_chart(fig, use_container_width=True)

  with col_topik:
    st.subheader("Topik Utama")
    st.markdown("""
        1. **Infrastruktur**
        2. **Pelayanan publik**
        3. **Bupati Karawang**
        4. **Pendidikan**
        5. **Banjir**
        6. **Transportasi**
        7. **Lapangan kerja**
        """)

  st.markdown("---")

  # --- TABEL DETAIL KOMENTAR (PERSIS SEPERTI GAMBAR CONTOH) ---
  st.subheader("Tabel Data Sentimen Komentar / Postingan")

  # Buat tabel khusus sesuai 3 kolom yang diinginkan
  tabel_tampil = pd.DataFrame()
  tabel_tampil["Username"] = (
      df[kolom_user] if kolom_user else "anonim_" + df.index.astype(str)
  )
  tabel_tampil["Komentar / Teks"] = df[kolom_teks]
  tabel_tampil["Sentimen"] = df["Sentimen"]

  # Menampilkan tabel interaktif penuh di Streamlit
  st.dataframe(
      tabel_tampil,
      use_container_width=True,
      height=400,
      column_config={
          "Username": st.column_config.TextColumn(
              "Username", width="medium"
          ),
          "Komentar / Teks": st.column_config.TextColumn(
              "Teks Komentar", width="large"
          ),
          "Sentimen": st.column_config.TextColumn(
              "Kategori Sentimen", width="small"
          ),
      },
  )

else:
  st.error("File CSV tidak ditemukan di folder!")