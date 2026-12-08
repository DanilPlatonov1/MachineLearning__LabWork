"""Загрузка полного датасета creditcard (OpenML id 1597) и создание sample.csv.

    uv run python -m mlproject.make_sample
"""

from __future__ import annotations

from pathlib import Path

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

RAW = Path("data/raw")
SAMPLE = Path("data/sample.csv")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)

    print("Скачиваем датасет с OpenML (может занять пару минут, ~150 МБ)...")
    ds = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = ds.frame

    # приводим целевую колонку к 'Class', если пришла в другом регистре
    if "Class" not in df.columns:
        target_col = [c for c in df.columns if c.lower() == "class"][0]
        df = df.rename(columns={target_col: "Class"})

    # OpenML иногда возвращает Class как category/строку — приводим к int
    df["Class"] = df["Class"].astype(int)

    # добавляем id для проверки утечек
    df.insert(0, "row_id", range(len(df)))

    df.to_csv(RAW / "dataset.csv", index=False)
    print(f"full: {df.shape}, fraud share: {df['Class'].mean():.5f}")

    # стратифицированная выборка до 5 МБ
    sample, _ = train_test_split(
        df,
        train_size=min(20000, len(df) - 1),
        stratify=df["Class"],
        random_state=42,
    )
    float_cols = sample.select_dtypes(include=["float64", "float32"]).columns
    sample[float_cols] = sample[float_cols].round(4)

    sample.to_csv(SAMPLE, index=False)
    sample.to_csv(SAMPLE, index=False)
    size_mb = SAMPLE.stat().st_size / 1024 / 1024
    print(
        f"sample: {sample.shape}, {size_mb:.2f} MB, "
        f"fraud share: {sample['Class'].mean():.5f}"
    )


if __name__ == "__main__":
    main()