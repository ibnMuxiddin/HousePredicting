import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# ──────────────────────────────────────────────
# Sahifa sozlamalari
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Toshkent Uylari Narxi",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Asosiy sarlavha */
    .main-title {
        text-align: center;
        padding: 0.5rem 0 0.2rem 0;
    }
    .main-subtitle {
        text-align: center;
        color: #6c757d;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    /* Natija kartasi */
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: white;
        margin: 1.5rem 0;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .prediction-card h2 {
        font-size: 2.5rem;
        margin: 0.5rem 0;
        font-weight: 700;
    }
    .prediction-card p {
        font-size: 1rem;
        opacity: 0.9;
        margin: 0;
    }

    /* Bo'lim ajratuvchi */
    .section-divider {
        border: none;
        height: 2px;
        background: linear-gradient(to right, transparent, #e0e0e0, transparent);
        margin: 2rem 0;
    }

    /* KPI kartochkalar */
    .kpi-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #e9ecef;
    }
    .kpi-card h3 {
        color: #495057;
        font-size: 0.85rem;
        font-weight: 500;
        margin-bottom: 0.3rem;
    }
    .kpi-card h2 {
        color: #212529;
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #fafbfc;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Ma'lumotlarni va modelni yuklash
# ──────────────────────────────────────────────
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

# ──────────────────────────────────────────────
# Asosiy sarlavha
# ──────────────────────────────────────────────
st.markdown('<h1 class="main-title">🏠 Toshkent Shahri — Uy Narxini Bashorat Qilish</h1>', unsafe_allow_html=True)
st.markdown('<p class="main-subtitle">Machine Learning yordamida Toshkent shahridagi uylarning taxminiy narxini bilib oling</p>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Sidebar — umumiy ma'lumot va filtrlar
# ──────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/2/20/Coat_of_arms_of_Tashkent.svg/150px-Coat_of_arms_of_Tashkent.svg.png", width=80)
    st.markdown("### ℹ️ Loyiha haqida")
    st.markdown(
        "Bu loyiha **CRISP-DM** metodologiyasi asosida "
        "Toshkent shahridagi uylarning narxini bashorat qilish uchun yaratilgan."
    )
    st.markdown("---")
    st.markdown("**Model:** Random Forest Regressor")
    st.markdown("**R² Score:** 0.6979")
    st.markdown("**RMSE:** $10,705")
    st.markdown("---")
    st.markdown(
        "📂 [GitHub Repository](https://github.com/ibnMuxiddin/HousePredicting)"
    )

# ──────────────────────────────────────────────
# Tablar
# ──────────────────────────────────────────────
tab1, tab2 = st.tabs(["💰 Narxni Bashorat Qilish", "📊 Ma'lumotlar Tahlili"])

# ══════════════════════════════════════════════
# TAB 1: Kalkulyator
# ══════════════════════════════════════════════
with tab1:
    if model is None:
        st.error("Model fayli topilmadi! (`models/best_model.joblib.gz`)")
    elif df is None:
        st.error("Ma'lumotlar fayli topilmadi! (`data/cleaned_housing_data.csv`)")
    else:
        st.markdown("#### Uy parametrlarini kiriting")

        col1, col2, col3 = st.columns(3)

        with col1:
            districts = sorted(df['district'].unique().tolist())
            district = st.selectbox("🏘️ Tuman", districts)
            rooms = st.slider("🚪 Xonalar soni", min_value=1, max_value=6, value=2)

        with col2:
            size = st.number_input("📐 Uy maydoni (kv.m)", min_value=10.0, max_value=300.0, value=55.0, step=1.0)
            level = st.number_input("🔼 Qavat", min_value=1, max_value=20, value=3, step=1)

        with col3:
            max_levels = st.number_input("🏗️ Binodagi jami qavatlar", min_value=1, max_value=25, value=5, step=1)

            if level > max_levels:
                st.warning("⚠️ Qavat umumiy qavatlardan katta bo'lishi mumkin emas!")

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # Bashorat tugmasi
        if st.button("🔍  Narxni Hisoblash", type="primary", use_container_width=True):
            if level > max_levels:
                st.error("Iltimos, qavatlarni to'g'ri kiriting.")
            else:
                input_df = pd.DataFrame([{
                    'district': district,
                    'rooms': rooms,
                    'size': size,
                    'level': level,
                    'max_levels': max_levels
                }])

                prediction = model.predict(input_df)[0]

                # Chiroyli natija kartasi
                st.markdown(f"""
                <div class="prediction-card">
                    <p>Bashorat qilingan narx</p>
                    <h2>${prediction:,.0f}</h2>
                    <p>{district} · {rooms} xona · {size:.0f} kv.m · {level}-qavat</p>
                </div>
                """, unsafe_allow_html=True)

                st.info("💡 Eslatma: bu narx faqat taxminiy bo'lib, real bozor holatiga ko'ra farq qilishi mumkin.")

# ══════════════════════════════════════════════
# TAB 2: Ma'lumotlar Tahlili (EDA)
# ══════════════════════════════════════════════
with tab2:
    if df is not None:
        # KPI kartochkalar
        k1, k2, k3, k4 = st.columns(4)

        with k1:
            st.markdown(f"""
            <div class="kpi-card">
                <h3>📋 Jami e'lonlar</h3>
                <h2>{df.shape[0]:,}</h2>
            </div>""", unsafe_allow_html=True)
        with k2:
            st.markdown(f"""
            <div class="kpi-card">
                <h3>💵 O'rtacha narx</h3>
                <h2>${df['price'].mean():,.0f}</h2>
            </div>""", unsafe_allow_html=True)
        with k3:
            st.markdown(f"""
            <div class="kpi-card">
                <h3>📐 O'rtacha maydon</h3>
                <h2>{df['size'].mean():.0f} kv.m</h2>
            </div>""", unsafe_allow_html=True)
        with k4:
            st.markdown(f"""
            <div class="kpi-card">
                <h3>🏘️ Tumanlar soni</h3>
                <h2>{df['district'].nunique()}</h2>
            </div>""", unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ── 1. Tumanlar bo'yicha o'rtacha narx ──
        st.subheader("Tumanlar bo'yicha o'rtacha uy narxlari")
        avg_price = (
            df.groupby('district')['price']
            .mean()
            .sort_values(ascending=True)
            .reset_index()
        )
        fig1 = px.bar(
            avg_price, x='price', y='district',
            orientation='h',
            labels={'price': "O'rtacha narx (USD)", 'district': 'Tuman'},
            color='price',
            color_continuous_scale='Viridis',
        )
        fig1.update_layout(
            height=450,
            showlegend=False,
            coloraxis_showscale=False,
            yaxis_title=None,
            xaxis_title="O'rtacha narx (USD)",
            margin=dict(l=0, r=20, t=10, b=0),
        )
        st.plotly_chart(fig1, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ── 2. Maydon va Narx o'rtasidagi bog'liqlik ──
        st.subheader("Uy maydoni va narxi o'rtasidagi bog'liqlik")
        fig2 = px.scatter(
            df, x='size', y='price',
            color='rooms',
            labels={'size': 'Maydon (kv.m)', 'price': 'Narx (USD)', 'rooms': 'Xonalar'},
            opacity=0.55,
            color_continuous_scale='Deep',
        )
        fig2.update_layout(
            height=450,
            margin=dict(l=0, r=20, t=10, b=0),
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # ── 3. Xonalar soni bo'yicha taqsimot ──
        st.subheader("Xonalar soni bo'yicha e'lonlar taqsimoti")
        rooms_count = df['rooms'].value_counts().sort_index().reset_index()
        rooms_count.columns = ['rooms', 'count']
        fig3 = px.bar(
            rooms_count, x='rooms', y='count',
            labels={'rooms': 'Xonalar soni', 'count': "E'lonlar soni"},
            color='count',
            color_continuous_scale='Tealgrn',
        )
        fig3.update_layout(
            height=400,
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=0, r=20, t=10, b=0),
        )
        st.plotly_chart(fig3, use_container_width=True)

    else:
        st.warning("Ma'lumotlar topilmadi.")
