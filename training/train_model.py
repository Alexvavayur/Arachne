
import csv
from pathlib import Path
from sklearn.inspection import permutation_importance
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Пути к файлам проекта
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "training_data.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "accountguard_model.pkl"


# Характеристики, которые получает модель
FEATURE_COLUMNS = [
    "NR",
    "NU",
    "FF",
    "FUA",
    "MIT_mean",
    "MIT_median",
    "MIT_max",
    "MIT_min",
    "SIT",
    "APU",
    "successful_attempts",
    "failed_attempts",
    "unique_user_agents"
]


# Названия классов
CLASS_NAMES = {
    0: "Normal",
    1: "Password Spraying",
    2: "Credential Stuffing",
    3: "Unusual Activity"
}


def load_dataset(path):
    """Загружает характеристики и метки из CSV."""

    X = []
    y = []

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = set(FEATURE_COLUMNS + ["label"])

        if not reader.fieldnames:
            raise ValueError("CSV-файл пустой или не содержит заголовков.")

        missing = required_columns - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"В CSV отсутствуют столбцы: {sorted(missing)}"
            )

        for row in reader:
            features = [
                float(row[column])
                for column in FEATURE_COLUMNS
            ]

            label = int(row["label"])

            X.append(features)
            y.append(label)

    if not X:
        raise ValueError("В датасете нет строк для обучения.")

    if not set(y).issubset(CLASS_NAMES):
        raise ValueError("Обнаружена неизвестная метка класса.")

    return X, y


def train_model(X_train, y_train):
    """Создаёт и обучает модель Random Forest."""

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    """Проверяет качество обученной модели."""

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n=== РЕЗУЛЬТАТЫ ОБУЧЕНИЯ ===")

    print(f"\nAccuracy: {accuracy:.4f}")

    print("\nОтчёт по классам:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=list(CLASS_NAMES.keys()),
            target_names=list(CLASS_NAMES.values()),
            zero_division=0
        )
    )

    print("Матрица ошибок:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=list(CLASS_NAMES.keys())
        )
    )

def evaluate_model(model, X_test, y_test):
    # Код оценки модели
    ...


# НОВАЯ ФУНКЦИЯ
def analyze_feature_importance(model, X_test, y_test):
    print("\n=== ВАЖНОСТЬ ПРИЗНАКОВ ===")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="f1_macro",
        n_jobs=-1
    )

    importance = sorted(
        zip(FEATURE_COLUMNS, result.importances_mean),
        key=lambda item: item[1],
        reverse=True
    )

    print("\nПризнак                    Важность")

    for name, value in importance:
        print(f"{name:25} {value:.5f}")


def main():
    print("=== AccountGuard: обучение модели ===")

    # 1. Загрузка данных
    X, y = load_dataset(DATASET_PATH)

    print(f"Загружено групп: {len(X)}")

    # 2. Разделение данных
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Групп для обучения: {len(X_train)}")
    print(f"Групп для проверки: {len(X_test)}")

    # 3. Обучение
    model = train_model(X_train, y_train)

    print("\nОбучение завершено.")

    # 4. Проверка качества
    evaluate_model(model, X_test, y_test)
    analyze_feature_importance(model, X_test, y_test)

    # 5. Сохранение модели
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "class_names": CLASS_NAMES
        },
        MODEL_PATH
    )

    print(f"\nМодель сохранена: {MODEL_PATH}")


if __name__ == "__main__":
    main()
