
"""
AccountGuard: генератор синтетического датасета.

Запуск из корневой папки проекта:
    .venv\Scripts\python.exe generate_dataset.py

Использует:
    model.data_loader.read_csv
    model.feature_builder.data_maker

Создаёт:
    data/training_events.csv
    data/training_data.csv
    data/dataset_description.txt
"""

import csv
import math
import random
import statistics

from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from model.data_loader import read_csv
from model.feature_builder import data_maker


# ============================================================
# 1. НАСТРОЙКИ
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

EVENTS_PATH = DATA_DIR / "training_events.csv"
FEATURES_PATH = DATA_DIR / "training_data.csv"
DESCRIPTION_PATH = DATA_DIR / "dataset_description.txt"
TEMP_EVENTS_PATH = DATA_DIR / "_training_events_validation.csv"

RANDOM_SEED = 42

# 750 групп каждого класса = 3000 групп.
GROUPS_PER_CLASS = 750

CLASS_NAMES = {
    0: "Normal",
    1: "Password Spraying",
    2: "Credential Stuffing",
    3: "Unusual Activity",
}

EVENT_COLUMNS = [
    "event_id",
    "timestamp",
    "account_id",
    "ip_address",
    "user_agent",
    "device_id",
    "country",
    "language",
    "status",
    "session_id",
]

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
    "unique_user_agents",
]


# ============================================================
# 2. ИСХОДНЫЕ ДАННЫЕ
# ============================================================

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Safari/605.1",
    "Mozilla/5.0 (X11; Linux x86_64) Firefox/121.0",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_2) Mobile/15E148",
    "Mozilla/5.0 (Linux; Android 10) Chrome/120.0 Mobile",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Edge/120.0",
    "Python-urllib/3.11",
    "CustomClient/1.0",
]

COUNTRIES = [
    "US", "DE", "GB", "CA", "FR", "JP", "NL"
]

LANGUAGES = [
    "en-US", "de-DE", "fr-FR", "ja-JP", "en-GB"
]


# ============================================================
# 3. ПРОФИЛИ ГЕНЕРАЦИИ
# ============================================================

# Каждый класс имеет несколько вариантов поведения.
# Диапазоны частично пересекаются, поэтому отдельный
# признак не должен однозначно определять класс.

PROFILES = {
    0: [
        # Обычная спокойная активность.
        {
            "nr": (3, 12),
            "failure": (0.02, 0.25),
            "gap": (20, 240),
            "accounts": (0.15, 0.60),
            "agents": (1, 2),
            "timing": "steady",
        },
        # Активный пользователь.
        {
            "nr": (10, 28),
            "failure": (0.05, 0.40),
            "gap": (8, 120),
            "accounts": (0.10, 0.45),
            "agents": (1, 3),
            "timing": "mixed",
        },
        # Общая сеть или несколько устройств.
        {
            "nr": (5, 24),
            "failure": (0.10, 0.45),
            "gap": (10, 180),
            "accounts": (0.30, 0.70),
            "agents": (1, 4),
            "timing": "irregular",
        },
    ],

    1: [
        # Много разных аккаунтов.
        {
            "nr": (8, 22),
            "failure": (0.35, 0.85),
            "gap": (8, 100),
            "accounts": (0.65, 1.00),
            "agents": (1, 2),
            "timing": "steady",
        },
        # Более интенсивная активность.
        {
            "nr": (15, 35),
            "failure": (0.40, 0.90),
            "gap": (2, 50),
            "accounts": (0.70, 1.00),
            "agents": (1, 3),
            "timing": "bursty",
        },
        # Менее очевидный вариант.
        {
            "nr": (8, 30),
            "failure": (0.25, 0.75),
            "gap": (3, 120),
            "accounts": (0.45, 0.90),
            "agents": (2, 4),
            "timing": "irregular",
        },
    ],

    2: [
        # Разнообразная активность по аккаунтам.
        {
            "nr": (8, 35),
            "failure": (0.20, 0.85),
            "gap": (1, 90),
            "accounts": (0.40, 1.00),
            "agents": (2, 6),
            "timing": "bursty",
        },
        # Более медленная активность.
        {
            "nr": (6, 22),
            "failure": (0.15, 0.75),
            "gap": (10, 150),
            "accounts": (0.40, 0.90),
            "agents": (1, 4),
            "timing": "steady",
        },
        # Неодинаковые интервалы и клиенты.
        {
            "nr": (10, 32),
            "failure": (0.25, 0.80),
            "gap": (2, 100),
            "accounts": (0.25, 0.80),
            "agents": (2, 7),
            "timing": "irregular",
        },
    ],

    3: [
        # Необычные временные промежутки.
        {
            "nr": (3, 30),
            "failure": (0.05, 0.80),
            "gap": (1, 180),
            "accounts": (0.10, 0.90),
            "agents": (2, 8),
            "timing": "bursty",
        },
        # Частая смена клиентских программ.
        {
            "nr": (4, 28),
            "failure": (0.05, 0.65),
            "gap": (2, 200),
            "accounts": (0.10, 0.85),
            "agents": (2, 8),
            "timing": "irregular",
        },
        # Необычная, но потенциально нормальная активность.
        {
            "nr": (3, 25),
            "failure": (0.02, 0.55),
            "gap": (5, 240),
            "accounts": (0.10, 0.80),
            "agents": (1, 6),
            "timing": "mixed",
        },
    ],
}


# ============================================================
# 4. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def parse_timestamp(value):
    """Преобразует строку времени в datetime."""

    if isinstance(value, datetime):
        return value

    value = str(value).strip()

    if value.endswith("Z"):
        value = value[:-1] + "+00:00"

    return datetime.fromisoformat(value)


def parse_date(value):
    """Преобразует значение даты в date."""

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    return date.fromisoformat(str(value)[:10])


def write_csv(path, rows, fieldnames):
    """Записывает список словарей в CSV."""

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def random_range(rng, limits):
    """Случайное число из заданного диапазона."""

    return rng.uniform(limits[0], limits[1])


# ============================================================
# 5. ВЫБОР ПАРАМЕТРОВ СЦЕНАРИЯ
# ============================================================

def scenario_parameters(label, rng):

    profile = rng.choice(PROFILES[label])

    nr = rng.randint(*profile["nr"])

    failure_probability = random_range(
        rng,
        profile["failure"]
    )

    mean_gap = random_range(
        rng,
        profile["gap"]
    )

    account_factor = random_range(
        rng,
        profile["accounts"]
    )

    account_count = max(
        1,
        min(nr, round(nr * account_factor))
    )

    agent_count = rng.randint(
        *profile["agents"]
    )

    agent_count = min(
        agent_count,
        len(USER_AGENTS),
        nr
    )

    return (
        nr,
        failure_probability,
        mean_gap,
        account_count,
        agent_count,
        profile["timing"],
    )


# ============================================================
# 6. ГЕНЕРАЦИЯ ВРЕМЕННЫХ ПРОМЕЖУТКОВ
# ============================================================

def generate_gaps(nr, mean_gap, timing, rng):

    gaps = []

    for _ in range(nr - 1):

        if timing == "steady":
            # Относительно равномерные промежутки.
            gap = rng.uniform(
                mean_gap * 0.5,
                mean_gap * 1.5
            )

        elif timing == "bursty":
            # Чередование коротких и длинных промежутков.
            if rng.random() < 0.75:
                gap = rng.expovariate(
                    1.0 / max(mean_gap * 0.35, 0.1)
                )
            else:
                gap = rng.expovariate(
                    1.0 / max(mean_gap * 2.0, 0.1)
                )

        elif timing == "irregular":
            # Более разнообразные промежутки.
            gap = rng.lognormvariate(
                math.log(max(mean_gap, 0.1)),
                0.8
            )

        else:
            # Смешанный вариант.
            mode = rng.choice([
                "steady",
                "bursty",
                "irregular"
            ])

            return generate_gaps(
                nr,
                mean_gap,
                mode,
                rng
            )

        gaps.append(max(0.25, gap))

    return gaps


# ============================================================
# 7. ГЕНЕРАЦИЯ ОДНОЙ ГРУППЫ
# ============================================================

def generate_group(
    ip,
    event_date,
    label,
    first_number,
    rng
):

    (
        nr,
        failure_probability,
        mean_gap,
        account_count,
        agent_count,
        timing,
    ) = scenario_parameters(label, rng)

    accounts = [
        f"acc_{first_number}_{i:03d}"
        for i in range(account_count)
    ]

    agents = rng.sample(
        USER_AGENTS,
        agent_count
    )

    country = rng.choice(COUNTRIES)
    language = rng.choice(LANGUAGES)

    start_seconds = rng.randint(
        0,
        12 * 60 * 60
    )

    current = (
        datetime.combine(event_date, time.min)
        + timedelta(seconds=start_seconds)
    )

    gaps = generate_gaps(
        nr,
        mean_gap,
        timing,
        rng
    )

    # Не позволяем событиям перейти на следующие сутки.
    available = (
        datetime.combine(
            event_date + timedelta(days=1),
            time.min
        ) - current
    ).total_seconds() - 1.0

    gap_sum = sum(gaps)

    if gap_sum > available:
        factor = available / gap_sum
        gaps = [gap * factor for gap in gaps]

    result = []
    number = first_number

    for i in range(nr):

        if i:
            current += timedelta(
                seconds=gaps[i - 1]
            )

        if current.date() != event_date:
            raise RuntimeError(
                f"Событие вышло за пределы даты: {ip}"
            )

        account = rng.choice(accounts)
        user_agent = rng.choice(agents)

        status = (
            "failure"
            if rng.random() < failure_probability
            else "success"
        )

        result.append({
            "event_id": f"event_{number:09d}",

            "timestamp": current.strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            ),

            "account_id": account,
            "ip_address": ip,
            "user_agent": user_agent,

            "device_id": (
                f"device_{rng.randint(1, 5000):05d}"
            ),

            "country": country,
            "language": language,
            "status": status,

            "session_id": (
                f"session_{number:09d}"
                if status == "success"
                else ""
            ),
        })

        number += 1

    return result, number


# ============================================================
# 8. НЕЗАВИСИМЫЙ РАСЧЁТ ПРИЗНАКОВ
# ============================================================

def independent_features(group):

    ordered = sorted(
        group,
        key=lambda event: parse_timestamp(
            event["timestamp"]
        )
    )

    nr = len(ordered)

    if not nr:
        raise ValueError("Обнаружена пустая группа.")

    accounts = {
        event["account_id"]
        for event in ordered
        if event.get("account_id")
    }

    user_agents = {
        event["user_agent"]
        for event in ordered
        if event.get("user_agent")
    }

    failed = sum(
        str(event["status"]).lower() == "failure"
        for event in ordered
    )

    succeeded = sum(
        str(event["status"]).lower()
        in ("success", "succes")
        for event in ordered
    )

    timestamps = [
        parse_timestamp(event["timestamp"])
        for event in ordered
    ]

    intervals = [
        (
            timestamps[i] - timestamps[i - 1]
        ).total_seconds()
        for i in range(1, len(timestamps))
    ]

    if any(interval < 0 for interval in intervals):
        raise AssertionError(
            "Нарушен порядок событий."
        )

    if intervals:

        mit_mean = statistics.mean(intervals)
        mit_median = statistics.median(intervals)
        mit_max = max(intervals)
        mit_min = min(intervals)
        sit = statistics.pstdev(intervals)

    else:
        mit_mean = None
        mit_median = None
        mit_max = None
        mit_min = None
        sit = None

    nu = len(accounts)
    ua_count = len(user_agents)

    return {
        "NR": nr,
        "NU": nu,
        "FF": failed / nr,
        "FUA": ua_count / nr,

        "MIT_mean": mit_mean,
        "MIT_median": mit_median,
        "MIT_max": mit_max,
        "MIT_min": mit_min,
        "SIT": sit,

        "APU": nr / nu if nu else 0.0,

        "successful_attempts": succeeded,
        "failed_attempts": failed,
        "unique_user_agents": ua_count,
    }


# ============================================================
# 9. ПРОВЕРКА РАСЧЁТОВ FEATURE BUILDER
# ============================================================

def verify_feature_row(actual, expected, key):

    for name in FEATURE_COLUMNS:

        if name not in actual:
            raise AssertionError(
                f"FeatureBuilder не вернул {name}: {key}"
            )

        actual_value = actual[name]
        expected_value = expected[name]

        if expected_value is None:

            if actual_value is not None:
                raise AssertionError(
                    f"{name}: ожидалось None, "
                    f"получено {actual_value}"
                )

        else:

            if not math.isclose(
                float(actual_value),
                float(expected_value),
                rel_tol=1e-7,
                abs_tol=1e-6
            ):

                raise AssertionError(
                    f"Ошибка расчёта {name} для {key}: "
                    f"FeatureBuilder={actual_value}, "
                    f"независимый расчёт={expected_value}"
                )


# ============================================================
# 10. ОСНОВНАЯ ГЕНЕРАЦИЯ ДАТАСЕТА
# ============================================================

def generate_dataset():

    rng = random.Random(RANDOM_SEED)

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=== AccountGuard: генерация датасета ===")

    # Диапазон 192.0.2.0/24 зарезервирован
    # для документации и примеров.
    base_date = (
        datetime.now(timezone.utc).date()
        - timedelta(days=30)
    )

    possible = [
        (
            f"192.0.2.{ip_number}",
            base_date + timedelta(days=offset)
        )

        for ip_number in range(1, 255)
        for offset in range(30)
    ]

    rng.shuffle(possible)

    total_groups = (
        GROUPS_PER_CLASS * len(CLASS_NAMES)
    )

    if total_groups > len(possible):
        raise ValueError(
            "Недостаточно уникальных сочетаний IP + дата."
        )

    selected = possible[:total_groups]

    labels_by_bucket = {}
    events = []

    number = 1
    position = 0

    # Создаём группы каждого класса.
    for label in CLASS_NAMES:

        for _ in range(GROUPS_PER_CLASS):

            ip, event_date = selected[position]
            position += 1

            key = (ip, event_date)

            if key in labels_by_bucket:
                raise AssertionError(
                    f"Повторная группа: {key}"
                )

            labels_by_bucket[key] = label

            group, number = generate_group(
                ip,
                event_date,
                label,
                number,
                rng
            )

            events.extend(group)

    print(f"Событий создано: {len(events)}")
    print(f"Групп создано: {len(labels_by_bucket)}")

    try:

        # ----------------------------------------------------
        # Проверка загрузчика данных.
        # ----------------------------------------------------

        write_csv(
            TEMP_EVENTS_PATH,
            events,
            EVENT_COLUMNS
        )

        loaded = read_csv(
            str(TEMP_EVENTS_PATH)
        )

        if not isinstance(loaded, list):
            raise TypeError(
                "read_csv() должен возвращать список."
            )

        if len(loaded) != len(events):
            raise AssertionError(
                "Изменилось количество событий после загрузки."
            )

        # ----------------------------------------------------
        # Расчёт признаков настоящим FeatureBuilder.
        # ----------------------------------------------------

        features = data_maker(loaded)

        if not isinstance(features, list):
            raise TypeError(
                "build_features() должен возвращать список."
            )

        if len(features) != len(labels_by_bucket):
            raise AssertionError(
                f"Получено {len(features)} групп, "
                f"ожидалось {len(labels_by_bucket)}."
            )

        # ----------------------------------------------------
        # Восстанавливаем исходные группы событий.
        # ----------------------------------------------------

        raw_groups = defaultdict(list)

        for event in loaded:

            key = (
                event["ip_address"],
                parse_timestamp(
                    event["timestamp"]
                ).date()
            )

            raw_groups[key].append(event)

        if set(raw_groups) != set(labels_by_bucket):
            raise AssertionError(
                "Группы событий не совпадают с метками."
            )

        # ----------------------------------------------------
        # Проверяем каждую группу.
        # ----------------------------------------------------

        rows = []
        seen = set()

        for feature in features:

            if not isinstance(feature, dict):
                raise TypeError(
                    "Строка признаков не является словарём."
                )

            if (
                "ip_address" not in feature
                or "date" not in feature
            ):
                raise KeyError(
                    "Нет ip_address или date."
                )

            key = (
                feature["ip_address"],
                parse_date(feature["date"])
            )

            if key not in labels_by_bucket:
                raise AssertionError(
                    f"Неизвестная группа: {key}"
                )

            if key in seen:
                raise AssertionError(
                    f"Повторная группа: {key}"
                )

            seen.add(key)

            expected = independent_features(
                raw_groups[key]
            )

            verify_feature_row(
                feature,
                expected,
                key
            )

            row = dict(feature)
            row["label"] = labels_by_bucket[key]

            rows.append(row)

        if seen != set(labels_by_bucket):
            raise AssertionError(
                "Не все группы попали в датасет."
            )

        # ----------------------------------------------------
        # Проверяем количество каждого класса.
        # ----------------------------------------------------

        counts = Counter(
            row["label"]
            for row in rows
        )

        for label in CLASS_NAMES:

            if counts.get(label, 0) != GROUPS_PER_CLASS:
                raise AssertionError(
                    f"Класс {label}: "
                    f"получено {counts.get(label, 0)}, "
                    f"ожидалось {GROUPS_PER_CLASS}."
                )

        # ----------------------------------------------------
        # Проверяем числовые признаки.
        # ----------------------------------------------------

        for row in rows:

            for name in FEATURE_COLUMNS:

                if name not in row:
                    raise KeyError(
                        f"Отсутствует признак {name}."
                    )

                value = float(row[name])

                if not math.isfinite(value):
                    raise ValueError(
                        f"Некорректное значение {name}: {value}"
                    )

        # ----------------------------------------------------
        # Сохраняем итоговые файлы.
        # ----------------------------------------------------

        feature_columns = list(rows[0].keys())

        write_csv(
            EVENTS_PATH,
            events,
            EVENT_COLUMNS
        )

        write_csv(
            FEATURES_PATH,
            rows,
            feature_columns
        )

        # ----------------------------------------------------
        # Создаём описание датасета.
        # ----------------------------------------------------

        with DESCRIPTION_PATH.open(
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "AccountGuard — описание синтетического датасета\n"
            )

            file.write("=" * 55 + "\n\n")

            file.write(
                f"Количество событий: {len(events)}\n"
            )

            file.write(
                f"Количество групп: {len(rows)}\n"
            )

            file.write(
                f"Групп каждого класса: {GROUPS_PER_CLASS}\n"
            )

            file.write(
                f"Random seed: {RANDOM_SEED}\n\n"
            )

            file.write("Классы:\n")

            for label, name in CLASS_NAMES.items():

                file.write(
                    f"{label}: {name} — {counts[label]} групп\n"
                )

            file.write(
                "\nПризнаки рассчитаны штатной функцией "
                "model.feature_builder.build_features.\n"
            )

            file.write(
                "Каждая группа проверена независимым расчётом.\n"
            )

            file.write(
                "\nОграничения:\n"
                "- Данные полностью синтетические.\n"
                "- Метки описывают сценарии генерации.\n"
                "- Необычная активность не обязательно является атакой.\n"
                "- Текущие признаки не содержат информации "
                "о повторном использовании учётных данных.\n"
                "- Результаты нельзя автоматически переносить "
                "на реальные сайты.\n"
            )

        print("\nВсе проверки успешно пройдены!")

        print(f"События: {EVENTS_PATH}")
        print(f"Признаки: {FEATURES_PATH}")
        print(f"Описание: {DESCRIPTION_PATH}")

        print(
            f"Количество классов: "
            f"{dict(sorted(counts.items()))}"
        )

    finally:

        if TEMP_EVENTS_PATH.exists():
            TEMP_EVENTS_PATH.unlink()


# ============================================================
# 11. ЗАПУСК
# ============================================================

if __name__ == "__main__":
    generate_dataset()
