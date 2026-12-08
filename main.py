
from pathlib import Path

from model.data_loader import read_csv
from model.feature_builder import data_maker
from model.risk_analyser import RiskAnalyser
from model.HIBP import get_password_breaches_count

# Пути к файлам проекта
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "test_events.csv"
MODEL_PATH = BASE_DIR / "models" / "accountguard_model.pkl"


def main():

    print("=" * 55)
    print("              ACCOUNTGUARD ANALYSER")
    print("=" * 55)

    # 1. Проверяем наличие файлов
    if not DATA_PATH.exists():
        print(f"Ошибка: файл с данными не найден: {DATA_PATH}")
        return

    if not MODEL_PATH.exists():
        print(f"Ошибка: обученная модель не найдена: {MODEL_PATH}")
        print("Сначала запустите training/train_model.py")
        return

    # 2. Загружаем события авторизации
    print("\n[1/4] Загрузка событий авторизации...")

    events = read_csv(str(DATA_PATH))

    print(f"Загружено событий: {len(events)}")

    if not events:
        print("Файл не содержит событий.")
        return

    # 3. Формируем группы и рассчитываем признаки
    print("\n[2/4] Группировка событий и расчёт признаков...")

    groups = data_maker(events)

    print(f"Сформировано групп: {len(groups)}")

    if not groups:
        print("Не удалось сформировать группы.")
        return

    # 4. Загружаем модель
    print("\n[3/4] Загрузка модели машинного обучения...")

    analyser = RiskAnalyser(str(MODEL_PATH))

    print("Модель успешно загружена.")

    # 5. Анализируем каждую группу
    print("\n[4/4] Анализ групп событий...")
    print("=" * 55)

    for index, features in enumerate(groups, start=1):

        result = analyser.analyse(features)

        print(f"\nГРУППА №{index}")
        print("-" * 40)

        # Дополнительная информация о группе
        if "ip_address" in features:
            print(f"IP-адрес: {features['ip_address']}")

        if "date" in features:
            print(f"Дата: {features['date']}")

        # Выводим оценки всех классов
        print("\nОценки модели:")
        tab = []
        for class_name, probability in result["probabilities"].items():
            tab.append(probability)
        print(tab[1]*10+tab[2]*10+tab[3]*4)

        #hibp = get_password_breaches_count()

        print("-" * 40)

    print("\nАнализ завершён.")
    print("=" * 55)


if __name__ == "__main__":
    main()
