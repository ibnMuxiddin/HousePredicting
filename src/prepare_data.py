import pandas as pd
import os
import sys


def prepare_data():
    """Ma'lumotlarni yuklash, tozalash va saqlash."""
    # Skript qaysi papkadan ishga tushirilishidan qat'iy nazar,
    # loyiha ildiz papkasini aniqlash
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    print("Ma'lumotlarni yuklash...")
    url = 'https://raw.githubusercontent.com/anvarnarz/praktikum_datasets/main/housing_data_08-02-2021.csv'
    df = pd.read_csv(url)
    print(f"Boshlang'ich ma'lumotlar hajmi: {df.shape}")

    print("Ma'lumotlarni tozalash...")
    # Narx va maydonni raqamli formatga o'tkazish
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df['size'] = pd.to_numeric(df['size'], errors='coerce')

    # Bo'sh qiymatlarni o'chirish (agar narx yoki maydon NaN bo'lsa)
    df = df.dropna(subset=['price', 'size'])

    # Mantiqiy chegaralardan tashqaridagi qiymatlarni olib tashlash
    # Uy maydoni kamida 10 kv.m, narxi kamida 1000 dollar bo'lishi kerak
    df = df[df['size'] >= 10]
    df = df[df['price'] >= 1000]

    # Size ustuni uchun anomal qiymatlarni olib tashlash (IQR usuli - yuqori chegara)
    Q1_size = df['size'].quantile(0.25)
    Q3_size = df['size'].quantile(0.75)
    IQR_size = Q3_size - Q1_size
    df = df[df['size'] <= (Q3_size + 1.5 * IQR_size)]

    # Price ustuni uchun anomal qiymatlarni olib tashlash (IQR usuli - yuqori chegara)
    Q1_price = df['price'].quantile(0.25)
    Q3_price = df['price'].quantile(0.75)
    IQR_price = Q3_price - Q1_price
    df = df[df['price'] <= (Q3_price + 1.5 * IQR_price)]

    # Model uchun keraksiz ustunlarni o'chirish
    if 'location' in df.columns:
        df = df.drop(columns=['location'])

    print(f"Tozalangan ma'lumotlar hajmi: {df.shape}")

    # Tozalangan ma'lumotlarni saqlash
    output_dir = os.path.join(project_root, 'data')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'cleaned_housing_data.csv')
    df.to_csv(output_path, index=False)
    print(f"Ma'lumotlar muvaffaqiyatli saqlandi: {output_path}")


if __name__ == '__main__':
    prepare_data()
