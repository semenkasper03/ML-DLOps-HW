"""Локальное сравнение распределений прогнозов из двух CSV."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(source):
    """Прочитать CSV и проверить обязательный числовой столбец prediction."""
    try:
        frame = pd.read_csv(source, dtype=str, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Не удалось прочитать CSV. Проверьте файл и кодировку UTF-8.") from exc
    if "prediction" not in frame.columns:
        raise ValueError("В CSV нужна колонка prediction с прогнозами цены.")
    if frame.empty:
        raise ValueError("CSV не содержит строк с прогнозами.")
    values = pd.to_numeric(frame["prediction"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("prediction должен содержать только числа без пропусков, NaN и inf.")
    if (values < 0).any():
        raise ValueError("Прогнозы цены в prediction должны быть неотрицательными.")
    return values


def describe(values):
    """Стандартное отклонение считается по всей загруженной выборке (ddof=0)."""
    return {
        "Объектов": len(values), "Среднее": np.mean(values),
        "Медиана": np.median(values), "Стд. отклонение": np.std(values, ddof=0),
    }


def main():
    st.set_page_config(page_title="Сравнение прогнозов", layout="wide")
    st.title("Сравнение прогнозов цены")
    st.write("Загрузите два CSV с колонкой prediction. Дополнительные колонки игнорируются.")
    left, right = st.columns(2)
    base_file = left.file_uploader("Базовая выборка (CSV)", type="csv", key="base_csv")
    new_file = right.file_uploader("Новая выборка (CSV)", type="csv", key="new_csv")
    show_example = st.checkbox("Показать пример", value=True)

    if base_file is not None and new_file is not None:
        sources = (base_file, new_file)
        st.caption("Используются загруженные файлы.")
    elif base_file is not None or new_file is not None:
        st.info("Загрузите второй CSV, чтобы сравнить две выборки.")
        st.stop()
    elif show_example:
        directory = Path(__file__).resolve().parent / "examples"
        sources = (directory / "base_predictions.csv", directory / "new_predictions.csv")
        st.caption("Пример: сохраненные прогнозы из папки examples.")
    else:
        st.info("Загрузите оба CSV или включите показ примера.")
        st.stop()

    values = []
    for label, source in zip(("Базовая выборка", "Новая выборка"), sources):
        try:
            values.append(read_predictions(source))
        except ValueError as exc:
            st.error(f"{label}: {exc}")
            st.stop()
    base, new = values
    stats = pd.DataFrame([describe(base), describe(new)], index=["Базовая", "Новая"])
    st.subheader("Статистика")
    st.dataframe(stats.round(2), width="stretch")
    st.caption("Стандартное отклонение рассчитано с ddof=0, в единицах прогноза цены.")

    for column, metric in zip(st.columns(2), ("Среднее", "Медиана")):
        before, after = stats.loc["Базовая", metric], stats.loc["Новая", metric]
        percent = f"{(after - before) / before * 100:+.2f}%" if before != 0 else None
        column.metric(f"Изменение: {metric.lower()}", f"{after - before:+.2f}",
                      delta=percent, delta_color="off")
        if before == 0:
            column.caption("Процентное изменение не определено: базовое значение равно 0.")

    st.subheader("Распределения прогнозов")
    bins = np.histogram_bin_edges(np.concatenate([base, new]), bins=30)
    colors = ("#2563eb", "#f97316")
    labels = ("Базовая", "Новая")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for sample, label, color in zip((base, new), labels, colors):
        axes[0].hist(sample, bins=bins, density=True, alpha=0.45, label=label, color=color)
        ordered = np.sort(sample)
        axes[1].step(np.r_[ordered[0], ordered], np.r_[0, np.arange(1, len(sample) + 1) / len(sample)],
                     where="post", label=label, color=color)
    axes[0].set(title="Гистограмма плотности", xlabel="Прогноз цены", ylabel="Плотность")
    axes[1].set(title="Накопленная доля (ECDF)", xlabel="Прогноз цены", ylabel="Доля объектов")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.2)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
    st.caption("Общие интервалы и нормировка плотности позволяют сравнивать выборки разного размера.")
    st.info("Изменение распределения прогнозов само по себе не означает ухудшение качества модели. "
            "Для оценки качества нужны истинные цены и метрики ошибок.")


if __name__ == "__main__":
    main()
