import csv
from pathlib import Path


main_columns = {"timestamp","account_id","ip_address","user_agent","status"}


def read_csv(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"FileNotFoundError: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("CSV-empty or not exist a heading")

        missing = main_columns - set(reader.fieldnames)
        if missing:
            raise ValueError(
                "CSV not exist required columns"
                + ", ".join(sorted(missing))
            )

        logs = list(reader)

    if not logs:
        raise ValueError("CSV-file not exist a events")

    return logs
