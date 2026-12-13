# Disney+ Content Classifier

Aplikasi Streamlit untuk memprediksi apakah sebuah konten termasuk Movie atau TV Show.

## Isi project
- `app.py`: antarmuka web Streamlit.
- `tfidf_vectorizer.joblib`: TF-IDF vectorizer dari eksperimen.
- `random_forest_model.joblib`: model Random Forest.
- `requirements.txt`: dependensi aplikasi.

## Cara menjalankan secara lokal
1. Install Python.
2. Buka terminal pada folder project.
3. Jalankan:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Buka alamat lokal yang ditampilkan Streamlit.

## Deploy online
1. Upload seluruh isi folder project ini ke sebuah repository GitHub.
2. Buka Streamlit Community Cloud dan login menggunakan GitHub.
3. Pilih **Create app**, repository, branch, dan file utama `app.py`.
4. Klik **Deploy**. Setelah proses selesai, salin URL aplikasi yang diberikan.

## Catatan eksperimen
Aplikasi menggunakan preprocessing teks yang sama dengan notebook: gabungan kolom `listed_in`, `description`, `cast`, dan `director`, lalu lower-case, pembersihan karakter, dan TF-IDF.
Model Random Forest dibuat dengan `n_estimators=100`, `random_state=42`, dan `class_weight="balanced"`.
Pembagian data mengikuti notebook: 80:20, `random_state=42`, dan `stratify=y`.

Accuracy testing hasil pelatihan ulang: 0.8586 (85.86%).
Nilai ini perlu dibandingkan dengan output notebook yang terakhir dijalankan. Perbedaan versi library atau perubahan dataset dapat memengaruhi hasil.
