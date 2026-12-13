import re
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Disney+ Content Intelligence", page_icon="🎬", layout="wide", initial_sidebar_state="expanded")
BASE = Path(__file__).resolve().parent

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(circle at 85% 5%,rgba(66,125,255,.18),transparent 28%),linear-gradient(135deg,#050d19,#091a30 55%,#071426);color:#f5f7fb}
[data-testid="stHeader"]{background:rgba(5,13,25,.88)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#08172a,#0b2140);border-right:1px solid rgba(120,170,230,.18)}
.block-container{max-width:1250px;padding-top:2rem;padding-bottom:3rem}
.hero{border:1px solid rgba(128,174,232,.22);border-radius:23px;padding:30px 34px;background:linear-gradient(105deg,rgba(8,24,46,.97),rgba(13,43,82,.92) 58%,rgba(51,39,105,.78));box-shadow:0 18px 55px rgba(0,0,0,.25)}
.eyebrow{color:#69caff;font-size:.75rem;font-weight:800;letter-spacing:.18em;text-transform:uppercase}
.hero h1{color:white;font-size:clamp(2rem,4vw,3rem);margin:8px 0}.hero p{color:#d4dfef;max-width:800px;line-height:1.7}
.pill{display:inline-block;border:1px solid rgba(105,202,255,.42);color:#9bdcff;background:rgba(44,148,218,.12);border-radius:999px;padding:5px 11px;font-size:.76rem;margin:4px 5px 0 0}
.metric{background:rgba(16,43,75,.8);border:1px solid rgba(128,174,232,.2);border-radius:15px;padding:16px 18px;min-height:105px}
.metric-label{color:#aebbd0;font-size:.75rem;text-transform:uppercase;letter-spacing:.09em}.metric-value{color:white;font-size:1.55rem;font-weight:800;margin-top:7px}
.stTextInput label,.stTextArea label,.stSelectbox label{color:#eaf2ff!important;font-weight:600!important}
.stTextInput input,.stTextArea textarea{background:#102743!important;color:white!important;border:1px solid #29496e!important;border-radius:10px!important}
.stButton>button,.stFormSubmitButton>button{background:linear-gradient(90deg,#168eea,#7655df)!important;color:white!important;border:0!important;border-radius:10px!important;font-weight:800!important;min-height:45px}
footer,#MainMenu{visibility:hidden}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    raw = pd.read_csv(BASE / "disney_plus_titles.csv")
    data = raw.drop_duplicates().copy()
    for col in ["title", "director", "cast", "country", "listed_in", "description"]:
        data[col] = data[col].fillna("").astype(str).str.strip()
    data["country"] = data["country"].replace("", "Unknown")
    data["rating"] = data["rating"].fillna("Unknown").astype(str).str.strip()
    data = data.dropna(subset=["title", "description"])
    data["release_year"] = pd.to_numeric(data["release_year"], errors="coerce")
    return raw, data

@st.cache_resource
def load_artifacts():
    v = joblib.load(BASE / "tfidf_vectorizer.joblib")
    m = joblib.load(BASE / "random_forest_model.joblib")
    return v, m

try:
    raw_df, df = load_data()
    vectorizer, model = load_artifacts()
except Exception as e:
    st.error(f"File aplikasi belum lengkap atau gagal dibaca: {e}")
    st.stop()

def hero(title, desc, tag="MACHINE LEARNING PROJECT"):
    st.markdown(f'<div class="hero"><div class="eyebrow">{tag}</div><h1>{title}</h1><p>{desc}</p><span class="pill">TF-IDF</span><span class="pill">Random Forest</span><span class="pill">Text Classification</span></div>', unsafe_allow_html=True)

def metric(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div style="color:#aebbd0;font-size:.78rem">{note}</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div style="font-size:1.05rem;font-weight:800;letter-spacing:.14em;color:white">DISNEY<span style="color:#54c7ff">+</span> LAB</div>', unsafe_allow_html=True)
    st.caption("CONTENT INTELLIGENCE")
    st.markdown("---")
    page = st.radio("NAVIGASI", ["Dashboard", "Prediksi Konten", "Evaluasi Model", "Data", "Tentang"], format_func=lambda x: {"Dashboard":"🏠  Dashboard", "Prediksi Konten":"✨  Prediksi Konten", "Evaluasi Model":"📊  Evaluasi Model", "Data":"🗂️  Data", "Tentang":"ℹ️  Tentang"}[x])
    st.markdown("---")
    st.markdown("**Model aktif**\n\nTF-IDF + Random Forest\n\n**Kelas prediksi**\n\n🎬 Movie\n\n📺 TV Show")
    st.caption("Proyek Machine Learning · Disney+ Titles")

if page == "Dashboard":
    hero("Discover the world of Disney+", "Dashboard klasifikasi konten untuk mengeksplorasi katalog Disney+ dan melihat bagaimana Machine Learning membedakan Movie dengan TV Show.")
    total=len(df); movies=int((df.type=="Movie").sum()); shows=int((df.type=="TV Show").sum()); countries=df.country.nunique()
    a,b,c,d=st.columns(4)
    with a: metric("Total judul",f"{total:,}","Setelah pembersihan")
    with b: metric("Movie",f"{movies:,}",f"{movies/total*100:.1f}% dataset")
    with c: metric("TV Show",f"{shows:,}",f"{shows/total*100:.1f}% dataset")
    with d: metric("Negara",f"{countries:,}","Negara/wilayah tercatat")
    st.markdown("### Ringkasan katalog")
    l,r=st.columns(2)
    with l:
        st.markdown("**Komposisi jenis konten**")
        st.bar_chart(df.type.value_counts(), color="#39b9ff")
    with r:
        st.markdown("**Distribusi tahun rilis**")
        years=df.dropna(subset=["release_year"]).groupby("release_year").size().sort_index()
        st.line_chart(years, color="#9b82ff")
    st.markdown("### 10 genre teratas")
    genres=df.listed_in.str.split(", ").explode().value_counts().head(10).sort_values()
    st.bar_chart(genres, horizontal=True, color="#45b7e8")
    st.info("Ringkasan dihitung langsung dari disney_plus_titles.csv.")

elif page == "Prediksi Konten":
    hero("Content Type Predictor", "Masukkan informasi konten untuk memprediksi apakah judul termasuk Movie atau TV Show.", "AI CONTENT ANALYZER")
    l,r=st.columns([1.35,.85],gap="large")
    with l:
        with st.form("predict_form"):
            genres=st.text_input("Genre / kategori",placeholder="Animation, Family, Comedy")
            description=st.text_area("Deskripsi konten",height=150,placeholder="Tuliskan ringkasan cerita atau deskripsi...")
            cast=st.text_input("Pemeran (opsional)")
            director=st.text_input("Sutradara (opsional)")
            submit=st.form_submit_button("✨ ANALISIS JENIS KONTEN",use_container_width=True)
    with r:
        st.markdown("### Cara kerja")
        st.write("Informasi genre, deskripsi, pemeran, dan sutradara digabungkan. TF-IDF mengubah teks menjadi fitur numerik, lalu Random Forest menentukan kelas.")
        st.caption("Keluaran: Movie atau TV Show")
    if submit:
        if not genres.strip() and not description.strip(): st.warning("Isi minimal genre atau deskripsi terlebih dahulu.")
        else:
            combined=f"{genres} {description} {cast} {director}".lower()
            combined=re.sub(r"\s+"," ",re.sub(r"[^a-z0-9\s]"," ",combined)).strip()
            x=vectorizer.transform([combined]); pred=model.predict(x)[0]
            st.markdown("### Hasil prediksi")
            if pred=="Movie": st.success("🎬 Prediksi model: MOVIE")
            else: st.info("📺 Prediksi model: TV SHOW")
            if hasattr(model,"predict_proba"):
                probs=model.predict_proba(x)[0]; p1,p2=st.columns(2)
                for col,label,prob in zip([p1,p2],model.classes_,probs):
                    with col: metric(label,f"{prob*100:.2f}%","Estimasi probabilitas model")
                st.bar_chart(pd.Series(probs*100,index=model.classes_,name="Probabilitas (%)"),color="#54c7ff")
            st.caption("Probabilitas merupakan estimasi model, bukan kepastian mutlak.")

elif page == "Evaluasi Model":
    hero("Model Performance", "Perbandingan hasil Decision Tree dan Random Forest berdasarkan eksperimen pada notebook proyek.", "MODEL EVALUATION")
    st.info("Pembagian data 80:20, random_state=42, stratify berdasarkan kolom type. Angka berikut mengikuti output notebook.")
    a,b,c,d=st.columns(4)
    with a: metric("RF Accuracy","85.86%","290 data uji")
    with b: metric("Precision weighted","85.8%","Random Forest")
    with c: metric("Recall weighted","85.9%","Random Forest")
    with d: metric("F1-score weighted","85.8%","Random Forest")
    comparison=pd.DataFrame({"Accuracy":[.717,.859],"Precision":[.780,.858],"Recall":[.717,.859],"F1-Score":[.731,.858]},index=["Decision Tree","Random Forest"])
    st.markdown("### Perbandingan model")
    st.dataframe(comparison.style.format("{:.3f}"),use_container_width=True)
    st.bar_chart(comparison)
    st.markdown("### Confusion matrix — Random Forest")
    # Hitung ulang menggunakan data split dan model tersimpan yang sama dengan eksperimen.
    ev=df.dropna(subset=["title","description"]).copy()
    txt=(ev.listed_in.fillna("")+" "+ev.description.fillna("")+" "+ev.cast.fillna("")+" "+ev.director.fillna(""))
    txt=txt.str.lower().apply(lambda x:re.sub(r"[^a-z0-9\s]"," ",x)).str.replace(r"\s+"," ",regex=True).str.strip()
    _,Xtest,_,ytest=train_test_split(txt,ev.type,test_size=.2,random_state=42,stratify=ev.type)
    pred=model.predict(vectorizer.transform(Xtest))
    cm=confusion_matrix(ytest,pred,labels=["Movie","TV Show"])
    st.dataframe(pd.DataFrame(cm,index=["Aktual Movie","Aktual TV Show"],columns=["Prediksi Movie","Prediksi TV Show"]),use_container_width=True)
    st.caption(f"Jumlah data uji: {len(ytest)}. Confusion matrix dihitung ulang dari dataset dan artefak model.")
    x,y=st.columns(2)
    with x: metric("Rata-rata cross-validation","83.53%","5-fold accuracy")
    with y: metric("Standar deviasi","2.99%","5-fold cross-validation")
    st.warning("Accuracy bukan jaminan performa pada semua data baru. Perhatikan juga precision, recall, F1-score, dan distribusi kelas.")

elif page == "Data":
    hero("Explore the Dataset", "Lihat dataset Disney+, gunakan filter, dan eksplorasi karakteristik katalog.", "DATA EXPLORER")
    search=st.text_input("Cari judul atau kata pada deskripsi",placeholder="Ketik kata kunci...")
    a,b,c=st.columns(3)
    with a: type_filter=st.selectbox("Jenis konten",["Semua","Movie","TV Show"])
    with b: rating_filter=st.selectbox("Rating",["Semua"]+sorted(df.rating.dropna().astype(str).unique().tolist()))
    with c: year_filter=st.selectbox("Tahun rilis",["Semua"]+sorted(df.release_year.dropna().astype(int).unique().tolist(),reverse=True))
    filtered=df.copy()
    if type_filter!="Semua": filtered=filtered[filtered.type==type_filter]
    if rating_filter!="Semua": filtered=filtered[filtered.rating==rating_filter]
    if year_filter!="Semua": filtered=filtered[filtered.release_year==year_filter]
    if search.strip(): filtered=filtered[filtered.title.str.contains(search,case=False,na=False)|filtered.description.str.contains(search,case=False,na=False)]
    st.markdown(f"**{len(filtered):,} judul ditemukan**")
    cols=[x for x in ["show_id","type","title","director","cast","country","release_year","rating","duration","listed_in","description"] if x in filtered.columns]
    st.dataframe(filtered[cols],use_container_width=True,height=430)
    st.download_button("⬇️ Download data hasil filter (CSV)",filtered[cols].to_csv(index=False).encode("utf-8"),"disney_plus_filtered.csv","text/csv")
    l,r=st.columns(2)
    with l:
        st.markdown("**Distribusi rating**"); st.bar_chart(df.rating.value_counts().head(12),color="#39b9ff")
    with r:
        st.markdown("**Negara dengan judul terbanyak**")
        country=df.country.fillna("Unknown").str.split(", ").explode().value_counts().head(12).sort_values()
        st.bar_chart(country,horizontal=True,color="#9b82ff")

else:
    hero("About this project", "Aplikasi pembelajaran Machine Learning untuk klasifikasi jenis konten pada dataset Disney+.", "PROJECT INFORMATION")
    st.markdown("### Tujuan")
    st.write("Membangun model klasifikasi teks untuk mengidentifikasi konten menjadi Movie atau TV Show berdasarkan genre, deskripsi, pemeran, dan sutradara.")
    st.markdown("### Dataset")
    st.write(f"Dataset awal memiliki **{len(raw_df):,} baris** dan **{len(raw_df.columns)} kolom**. Setelah pembersihan duplikasi dan data penting yang kosong, terdapat **{len(df):,} judul**.")
    st.markdown("### Tahapan Machine Learning")
    for i,item in enumerate(["Pembersihan data dan penanganan nilai kosong","Penggabungan teks listed_in, description, cast, dan director","Pembagian data training dan testing 80:20","Ekstraksi fitur teks menggunakan TF-IDF","Pelatihan dan evaluasi Decision Tree serta Random Forest"],1): st.markdown(f"**{i}.** {item}")
    st.markdown("### Konfigurasi model")
    st.write("Random Forest menggunakan 100 estimator, random_state=42, dan class_weight='balanced'. TF-IDF menggunakan stop_words='english'.")
    st.info("Aplikasi ini dibuat untuk keperluan akademik. Prediksi merupakan keluaran model berdasarkan pola pada data pelatihan, bukan kebenaran mutlak.")
    st.markdown("### Pengembang")
    st.write("Muhammad Fadhel Rizqyano")
    st.caption("Proyek Machine Learning · Disney+ Content Classification")

st.markdown("---")
st.markdown('<p style="text-align:center;color:#8194ae;font-size:.82rem">DISNEY+ CONTENT INTELLIGENCE · EDUCATIONAL MACHINE LEARNING PROJECT</p>',unsafe_allow_html=True)
