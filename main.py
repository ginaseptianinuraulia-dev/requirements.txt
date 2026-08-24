import glob
import re
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 1. Cari file CSV Apify secara otomatis
files = glob.glob('*.csv')
if not files:
  print('ERROR: File CSV belum dimasukkan ke dalam folder ini!')
  exit()

nama_file = files[0]
print(f'Membaca data dari file: {nama_file}')
df = pd.read_csv(nama_file)

# 2. Deteksi kolom teks caption
kolom_teks = None
for col in ['caption', 'text', 'fullText', 'description']:
  if col in df.columns:
    kolom_teks = col
    break

if not kolom_teks:
  kolom_teks = df.columns[0]

print(f"Menggunakan kolom: '{kolom_teks}' untuk analisis sentimen.")


# Cleaning Teks
def bersihkan_teks(teks):
  teks = str(teks).lower()
  teks = re.sub(r'http\S+|www\S+|https\S+', '', teks, flags=re.MULTILINE)
  teks = re.sub(r'#\w+', '', teks)
  teks = re.sub(r'@\w+', '', teks)
  teks = re.sub(r'[^a-zA-Z0-9\s]', '', teks)
  return teks.strip()


df['clean_text'] = df[kolom_teks].apply(bersihkan_teks)

# 3. Muat Model AI IndoBERT Publik (mdhugol)
PRE_TRAINED_MODEL_NAME = 'mdhugol/indonesia-bert-sentiment-classification'
print('Memuat model AI IndoBERT... (Proses mengunduh model)')

tokenizer = AutoTokenizer.from_pretrained(PRE_TRAINED_MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    PRE_TRAINED_MODEL_NAME
)

label_mapping = {0: 'POSITIVE', 1: 'NEUTRAL', 2: 'NEGATIVE'}


def prediksi_sentimen(teks):
  if not teks:
    return 'NEUTRAL'
  try:
    inputs = tokenizer(
        teks,
        return_tensors='pt',
        truncation=True,
        max_length=512,
        padding=True,
    )
    with torch.no_grad():
      outputs = model(**inputs)
      probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
      label_id = torch.argmax(probs, dim=-1).item()
      return label_mapping.get(label_id, 'NEUTRAL')
  except:
    return 'NEUTRAL'


print('AI sedang menganalisis sentimen postingan hashtag Karawang...')
df['Sentimen'] = df['clean_text'].apply(prediksi_sentimen)

# 4. Tampilkan Tabel Ringkasan Analitik
print('\n' + '=' * 50)
print('     TABEL HASIL ANALISIS SENTIMEN HASHTAG     ')
print('=' * 50)
tabel = df['Sentimen'].value_counts().reset_index()
tabel.columns = ['Kategori Sentimen', 'Jumlah Postingan']
tabel['Persentase (%)'] = (tabel['Jumlah Postingan'] / len(df)) * 100
print(tabel.to_string(index=False))
print('=' * 50)

# 5. Tampilkan Grafik
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x='Sentimen',
    palette={'POSITIVE': '#2ecc71', 'NEGATIVE': '#e74c3c', 'NEUTRAL': '#f1c40f'},
)
plt.title(
    'Analitik Sentimen Hashtag Karawang\n(#aepsyaepuloh, #karawangmaju,'
    ' #bupatikarawang, #pemkabkarawang)'
)
plt.xlabel('Kategori Sentimen')
plt.ylabel('Jumlah Postingan')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()