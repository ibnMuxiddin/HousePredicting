import pandas as pd
import os
import joblib


def predict(district: str, rooms: int, size: float, level: int, max_levels: int):
    """Saqlangan modeldan foydalanib uy narxini bashorat qilish.

    Args:
        district: Tuman nomi (masalan: 'Чиланзарский').
        rooms: Xonalar soni.
        size: Uy maydoni (kv.m).
        level: Uy joylashgan qavat.
        max_levels: Binodagi umumiy qavatlar soni.

    Returns:
        Bashorat qilingan narx (USD).
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    model_path = os.path.join(project_root, 'models', 'best_model.joblib.gz')

    if not os.path.exists(model_path):
        print(f"Xato: {model_path} topilmadi.")
        print("Oldin 'python src/train.py' ni ishga tushiring.")
        return None

    pipeline = joblib.load(model_path)

    input_data = pd.DataFrame([{
        'district': district,
        'rooms': rooms,
        'size': size,
        'level': level,
        'max_levels': max_levels,
    }])

    prediction = pipeline.predict(input_data)[0]
    return prediction


if __name__ == '__main__':
    # Namuna: Chilanzar tumanida, 3 xonali, 65 kv.m, 4-qavat, 9-qavatli bino
    price = predict(
        district='Чиланзарский',
        rooms=3,
        size=65.0,
        level=4,
        max_levels=9,
    )
    if price is not None:
        print(f"Bashorat qilingan narx: ${price:,.0f}")
