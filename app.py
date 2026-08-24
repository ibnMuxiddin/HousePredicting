import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Sahifa sozlamalari
st.set_page_config(page_title="Toshkent Uylari Narxi", page_icon="🏠", layout="wide")

# Ma'lumotlarni va modelni yuklash funksiyalari
@st.cache_resource
def load_model():
    model_path = os.path.join('models', 'best_model.joblib.gz')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

@st.cache_data
def load_data():
    data_path = os.path.join('data', 'cleaned_housing_data.csv')
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

model = load_model()
df = load_data()

# Asosiy sarlavha
st.title("🏠 Toshkent Shahri Uylari Narxini Bashorat Qilish")
st.markdown("Ushbu ilova yordamida Toshkent shahridagi uylarning taxminiy narxini bilib olishingiz hamda ma'lumotlar tahlili bilan tanishishingiz mumkin.")

# Tablar orqali sahifalarni ajratish
tab1, tab2 = st.tabs(["💰 Narxni Bashorat Qilish", "📊 Ma'lumotlar Tahlili (EDA)"])

with tab1:
    st.header("Uy parametrlarini kiriting")
    
    if model is None:
        st.error("Model fayli topilmadi! (models/best_model.joblib.gz)")
    elif df is None:
        st.error("Ma'lumotlar fayli topilmadi! (data/cleaned_housing_data.csv)")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            districts = sorted(df['district'].unique().tolist())
            district = st.selectbox("Tuman (District)", districts)
            rooms = st.number_input("Xonalar soni", min_value=1, max_value=10, value=2, step=1)
            size = st.number_input("Uy maydoni (kv.m)", min_value=10.0, max_value=500.0, value=50.0, step=1.0)
            
        with col2:
            max_levels = st.number_input("Binodagi umumiy qavatlar soni", min_value=1, max_value=30, value=5, step=1)
            level = st.number_input("Uy joylashgan qavat", min_value=1, max_value=30, value=2, step=1)
            
            if level > max_levels:
                st.warning("Uy joylashgan qavat umumiy qavatlar sonidan katta bo'lishi mumkin emas!")
                
        if st.button("Narxni Bashorat Qilish", type="primary"):
            if level > max_levels:
                st.error("Iltimos, qavatlarni to'g'ri kiriting.")
            else:
                # Bashorat qilish
                input_df = pd.DataFrame([{
                    'district': district,
                    'rooms': rooms,
                    'size': size,
                    'level': level,
                    'max_levels': max_levels
                }])
                
                prediction = model.predict(input_df)[0]
                
                st.success(f"Bashorat qilingan narx: **${prediction:,.0f}**")
                st.info("Eslatma: Ushbu narx faqat taxminiydir va bozor holatiga ko'ra farq qilishi mumkin.")

with tab2:
    st.header("Ma'lumotlar Tahlili (EDA)")
    
    if df is not None:
        st.write(f"Jami ma'lumotlar soni: **{df.shape[0]}** ta e'lon")
        
        # Tumanlar bo'yicha o'rtacha narx
        st.subheader("Tumanlar bo'yicha o'rtacha uy narxlari")
        avg_price = df.groupby('district')['price'].mean().sort_values(ascending=False).reset_index()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=avg_price, x='price', y='district', ax=ax, palette='viridis')
        ax.set_xlabel("O'rtacha Narx (USD)")
        ax.set_ylabel("Tuman")
        st.pyplot(fig)
        
        # Maydon va Narx o'rtasidagi bog'liqlik
        st.subheader("Uy maydoni va narxi o'rtasidagi bog'liqlik")
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df, x='size', y='price', alpha=0.5, hue='rooms', palette='deep', ax=ax2)
        ax2.set_xlabel("Maydon (kv.m)")
        ax2.set_ylabel("Narx (USD)")
        st.pyplot(fig2)
        
        # Xonalar soni bo'yicha taqsimot
        st.subheader("Xonalar soni bo'yicha e'lonlar taqsimoti")
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        sns.countplot(data=df, x='rooms', ax=ax3, palette='Set2')
        ax3.set_xlabel("Xonalar soni")
        ax3.set_ylabel("E'lonlar soni")
        st.pyplot(fig3)
        
    else:
        st.warning("Ma'lumotlar topilmadi.")
