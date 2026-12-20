import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def read_predictions(file):
    data = pd.read_csv(file)
    if "prediction" not in data.columns:
        raise ValueError(f"В файле {file.name} нужна колонка prediction.")

    values = pd.to_numeric(data["prediction"], errors="coerce")
    if values.empty or not np.isfinite(values).all():
        raise ValueError(
            f"В колонке prediction файла {file.name} нужны числовые значения без пропусков."
        )
    return values


st.set_page_config(page_title="Анализ прогнозов цены")
st.title("Анализ прогнозов цены")
st.caption("Загрузи два CSV. В каждом нужна числовая колонка `prediction`.")

left, right = st.columns(2)
with left:
    baseline_file = st.file_uploader("Базовая выборка", type="csv", key="baseline")
with right:
    new_file = st.file_uploader("Новая выборка", type="csv", key="new")

if baseline_file is None or new_file is None:
    st.stop()

try:
    samples = {
        "Базовая": read_predictions(baseline_file),
        "Новая": read_predictions(new_file),
    }
except ValueError as error:
    st.error(str(error))
    st.stop()

summary = pd.DataFrame([
    {
        "Выборка": name,
        "Объектов": len(values),
        "Среднее": values.mean(),
        "Медиана": values.median(),
        "P05": values.quantile(0.05),
        "P95": values.quantile(0.95),
    }
    for name, values in samples.items()
])
st.subheader("Статистика предсказаний")
st.dataframe(summary.round(2), hide_index=True)

st.subheader("Распределение прогнозов")
bins = np.histogram_bin_edges(pd.concat(samples.values()), bins=30)
histogram = Figure(figsize=(8, 3.8), layout="constrained")
axis = histogram.subplots()

for (name, values), color in zip(samples.items(), ["#2563eb", "#d97706"]):
    axis.hist(
        values,
        bins=bins,
        weights=np.ones(len(values)) / len(values),
        alpha=0.55,
        color=color,
        label=name,
    )

axis.set(xlabel="Прогноз цены", ylabel="Доля объектов")
axis.yaxis.set_major_formatter(PercentFormatter(1))
axis.legend()
st.pyplot(histogram)

st.subheader("Медиана и разброс прогнозов")
boxplot = Figure(figsize=(8, 2.8), layout="constrained")
axis = boxplot.subplots()
axis.boxplot(
    list(samples.values()),
    tick_labels=list(samples),
    orientation="horizontal",
    flierprops={"markersize": 2, "alpha": 0.25},
)
axis.set_xlabel("Прогноз цены")
st.pyplot(boxplot)
