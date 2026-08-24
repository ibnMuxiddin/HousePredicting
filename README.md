# 🏠 Toshkent Housing Price Prediction

> 🌐 **Live Demo:** [Loyihani jonli ko'rish uchun bu yerni bosing (https://house-predicting.streamlit.app)](https://house-predicting.streamlit.app)

Toshkent shahridagi uylarning narxini Machine Learning algoritmlari yordamida bashorat qilish loyihasi.

This project predicts house prices in Tashkent using Machine Learning (Linear Regression & Random Forest Regressor).

## 📊 Ma'lumotlar to'plami / Dataset

- **Manba**: [anvarnarz/praktikum_datasets](https://github.com/anvarnarz/praktikum_datasets)
- **Hajmi**: ~7,500 ta e'lon (tozalangandan keyin ~6,725 ta)
- **Ustunlar**:

| Ustun | Tavsif |
|-------|--------|
| `district` | Uy joylashgan tuman |
| `rooms` | Xonalar soni |
| `size` | Uy maydoni (kv.m) |
| `level` | Uy joylashgan qavat |
| `max_levels` | Binodagi umumiy qavatlar soni |
| `price` | Uy narxi (USD) — **target** |

## 🏗️ Loyiha strukturasi / Project Structure

```
HousePredicting/
├── data/
│   └── cleaned_housing_data.csv    # Tozalangan ma'lumotlar
├── notebooks/
│   └── ToshkentHousing.ipynb       # EDA (Exploratory Data Analysis)
├── src/
│   ├── __init__.py
│   ├── prepare_data.py             # Ma'lumotlarni tozalash
│   ├── train.py                    # Modelni o'rgatish
│   └── predict.py                  # Narxni bashorat qilish
├── models/
│   └── best_model.joblib           # Saqlangan model (gitignore)
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 O'rnatish va ishga tushirish / Setup

1. **Kutubxonalarni o'rnatish:**
```bash
pip install -r requirements.txt
```

2. **Ma'lumotlarni yuklab olish va tozalash:**
```bash
python src/prepare_data.py
```

3. **Modelni o'rgatish:**
```bash
python src/train.py
```

4. **Narxni bashorat qilish (namuna skript orqali):**
```bash
python src/predict.py
```

5. **Streamlit interaktiv veb-ilovasini ishga tushirish:**
```bash
streamlit run app.py
```
Bu buyruq brauzerda loyihaning vizual taqdimotini (Kalkulyator va Grafiklar) ochadi. Loyihani [Streamlit Community Cloud](https://streamlit.io/cloud) ga yuklash orqali barchaga ochiq qilish mumkin.

## 📈 Model natijalari / Results

| Model | RMSE | R² Score |
|-------|------|----------|
| Linear Regression | 11,928 | 0.6249 |
| **Random Forest Regressor** | **10,705** | **0.6979** |

**Tanlangan model**: Random Forest Regressor (GridSearchCV bilan optimallashtirilgan)

**Eng yaxshi giperparametrlar:**
- `n_estimators`: 200
- `max_depth`: 15
- `min_samples_split`: 5

## 🛠️ Texnologiyalar / Tech Stack

- Python 3.10+
- pandas, NumPy
- scikit-learn (Pipeline, ColumnTransformer, GridSearchCV)
- matplotlib, seaborn (EDA uchun)
- joblib (modelni saqlash)
