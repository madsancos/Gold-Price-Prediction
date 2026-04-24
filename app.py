import streamlit as st
import joblib
import numpy as np

# 1. Başlık ve Tasarım
st.set_page_config(page_title="Altın Tahminleyici", page_icon="💰")
st.title("💰 Altın Fiyat Getiri Tahminleyici")
st.markdown("Bu araç, tarihsel veriler üzerinden altın piyasasındaki günlük getiri oranlarını tahmin eder.")

# 2. Modeli yükle
@st.cache_resource
def load_model():
    # Saf LinearRegression modelini yükle
    return joblib.load('gold_return_model.joblib')

model = load_model()

# 3. Kullanıcıdan giriş al
dunku_getiri = st.number_input("Dünkü Getiri Oranını Girin (%):", value=0.0)

# 4. Tahminleme
if st.button("Tahmin Et"):
    # [[dunku_getiri]] yapısı 1 satır 1 sütun demektir
    input_data = np.array([[dunku_getiri]]) 
    
    prediction = model.predict(input_data)
    
    # Sonucu göster
    st.success(f"Tahmini Bugünkü Getiri Oranı: %{prediction[0]:.4f}")

# 5. Ek bilgi ve İmza
st.info("Not: Bu model istatistiksel regresyon analizi yapar, yatırım tavsiyesi değildir.")

# İmza Kısmı (Gelişmiş Versiyon)
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center;'>
        <p><b>Serdar ÖNAL</b></p>
        <p style='font-size: 0.9em; color: #555;'>
            İnşaat Mühendisi | Yapay Zeka & Veri Bilimi Uygulayıcısı
        </p>
        <p style='font-size: 0.8em; color: #888;'>
            © 2026 | Sürdürülebilir Veri Analizi Projeleri
        </p>
    </div>
    """, 
    unsafe_allow_html=True
)