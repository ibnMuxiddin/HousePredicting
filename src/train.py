import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score


def train_models():
    """Modellarni o'rgatish, baholash va eng yaxshisini saqlash."""
    # Loyiha ildiz papkasini aniqlash
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    data_path = os.path.join(project_root, 'data', 'cleaned_housing_data.csv')
    if not os.path.exists(data_path):
        print(f"Xato: {data_path} fayli topilmadi.")
        print("Oldin 'python src/prepare_data.py' ni ishga tushiring.")
        return

    print("Ma'lumotlarni yuklash...")
    df = pd.read_csv(data_path)

    # X (features) va y (target) ga ajratish
    X = df.drop(columns=['price'])
    y = df['price']

    # Ustun turlarini aniqlash
    categorical_cols = ['district']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]

    print(f"Sonli ustunlar: {numerical_cols}")
    print(f"Kategoriya ustunlari: {categorical_cols}")

    # Preprocessing: sonli ustunlarni masshtablash, kategoriyalarni One-Hot Encoding
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
    )

    # Train/Test ga bo'lish
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Train hajmi: {X_train.shape[0]}, Test hajmi: {X_test.shape[0]}")
    print("Modellarni o'rgatish boshlandi...\n")

    # ============================================================
    # 1. Linear Regression (Pipeline bilan)
    # ============================================================
    lr_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', LinearRegression())
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
    lr_r2 = r2_score(y_test, lr_preds)

    print("--- Linear Regression Natijalari ---")
    print(f"  RMSE:     {lr_rmse:.2f}")
    print(f"  R2 Score: {lr_r2:.4f}\n")

    # ============================================================
    # 2. Random Forest Regressor (Pipeline + GridSearchCV bilan)
    # ============================================================
    rf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(random_state=42))
    ])

    # Giperparametrlarni qidirish
    param_grid = {
        'model__n_estimators': [100, 200],
        'model__max_depth': [None, 15, 25],
        'model__min_samples_split': [2, 5],
    }

    print("Random Forest uchun GridSearchCV ishga tushmoqda...")
    grid_search = GridSearchCV(
        rf_pipeline, param_grid,
        cv=3, scoring='neg_root_mean_squared_error',
        n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)

    best_rf_pipeline = grid_search.best_estimator_
    rf_preds = best_rf_pipeline.predict(X_test)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_r2 = r2_score(y_test, rf_preds)

    print(f"  Eng yaxshi parametrlar: {grid_search.best_params_}")
    print("\n--- Random Forest Regressor Natijalari ---")
    print(f"  RMSE:     {rf_rmse:.2f}")
    print(f"  R2 Score: {rf_r2:.4f}\n")

    # ============================================================
    # Eng yaxshi modelni saqlash
    # ============================================================
    if rf_rmse < lr_rmse:
        best_pipeline = best_rf_pipeline
        best_name = "Random Forest Regressor"
    else:
        best_pipeline = lr_pipeline
        best_name = "Linear Regression"

    model_dir = os.path.join(project_root, 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'best_model.joblib.gz')
    joblib.dump(best_pipeline, model_path, compress=('gzip', 3))
    print(f"Eng yaxshi model ({best_name}) saqlandi: {model_path}")

    # Natijalar xulosasi
    print("\n" + "=" * 50)
    print("NATIJALAR XULOSASI")
    print("=" * 50)
    print(f"  Linear Regression  ->  RMSE: {lr_rmse:.2f}  |  R2: {lr_r2:.4f}")
    print(f"  Random Forest      ->  RMSE: {rf_rmse:.2f}  |  R2: {rf_r2:.4f}")
    print(f"  Tanlangan model: {best_name}")
    print("=" * 50)


if __name__ == '__main__':
    train_models()
