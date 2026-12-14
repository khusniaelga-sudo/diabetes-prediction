import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Diabetes", page_icon="🩺", layout="centered")

@st.cache_resource
def load_assets():
    model = joblib.load("model_rf_diabetes.joblib")
    scaler = joblib.load("scaler_diabetes.joblib")
    fitur_kolom = joblib.load("fitur_kolom_diabetes.joblib")
    return model, scaler, fitur_kolom

st.title("🩺 Sistem Prediksi Risiko Diabetes")
st.write("Masukkan data klinis dan profil pasien untuk memprediksi risiko diabetes menggunakan model **Random Forest**.")

try:
    model, scaler, fitur_kolom = load_assets()
except Exception as e:
    st.error(f"Gagal memuat file model/scaler/fitur: {e}")
    st.info("Pastikan file model_rf_diabetes.joblib, scaler_diabetes.joblib, dan fitur_kolom_diabetes.joblib sudah tersedia di direktori kerja.")
    st.stop()

with st.form("form_prediksi_diabetes"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Jenis Kelamin",
            options=["Female", "Male", "Other"],
            format_func=lambda x: {"Female": "Perempuan (Female)", "Male": "Laki-laki (Male)", "Other": "Lainnya (Other)"}[x],
        )
        age = st.slider("Usia (Tahun)", min_value=1.0, max_value=100.0, value=45.0, step=1.0)
        hypertension = st.selectbox("Riwayat Hipertensi", options=[0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
        heart_disease = st.selectbox("Penyakit Jantung", options=[0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")

    with col2:
        smoking_history = st.selectbox(
            "Riwayat Merokok",
            options=["never", "No Info", "former", "current", "not current", "ever"],
            format_func=lambda x: {
                "never": "Tidak Pernah (never)",
                "No Info": "Tidak Ada Info (No Info)",
                "former": "Mantan Perokok (former)",
                "current": "Perokok Aktif (current)",
                "not current": "Tidak Saat Ini (not current)",
                "ever": "Pernah Merokok (ever)",
            }[x],
        )
        bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=95.0, value=25.5, step=0.1)
        hba1c_level = st.slider("Kadar HbA1c (%)", min_value=3.5, max_value=15.0, value=5.7, step=0.1)
        blood_glucose_level = st.slider("Glukosa Darah (mg/dL)", min_value=50, max_value=350, value=120, step=1)

    submitted = st.form_submit_button("Prediksi Risiko Diabetes", use_container_width=True)

if submitted:
    data_mentah = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c_level,
        "blood_glucose_level": blood_glucose_level,
    }])

    data_encoded = pd.get_dummies(data_mentah)
    data_final = data_encoded.reindex(columns=fitur_kolom, fill_value=0)
    data_scaled = scaler.transform(data_final)

    prediksi = model.predict(data_scaled)[0]
    probabilitas = model.predict_proba(data_scaled)[0]
    prob_negatif = probabilitas[0] * 100
    prob_positif = probabilitas[1] * 100

    st.divider()
    if prediksi == 1:
        st.error(f"**Hasil Prediksi: POSITIF / BERISIKO DIABETES (1)**")
        st.metric("Probabilitas Risiko Diabetes", f"{prob_positif:.2f}%")
    else:
        st.success(f"**Hasil Prediksi: NEGATIF / TIDAK DIABETES (0)**")
        st.metric("Probabilitas Tidak Diabetes", f"{prob_negatif:.2f}%", delta=f"Risiko: {prob_positif:.2f}%", delta_color="inverse")
