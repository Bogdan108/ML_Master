from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import r2_score

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "car_price_model.pickle"
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"

UNIT_COLUMNS = ["mileage", "engine", "max_power"]
NUM_COLUMNS = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
CAT_COLUMNS = ["fuel", "seller_type", "transmission", "owner"]
REQUIRED_COLUMNS = ["year", "km_driven", *CAT_COLUMNS, *UNIT_COLUMNS, "seats"]

st.set_page_config(page_title="Цена автомобиля", layout="wide")


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    df = pd.read_csv(TRAIN_URL)
    df = df.drop_duplicates(df.columns.drop("selling_price"), ignore_index=True)
    return parse_units(df.drop(columns="torque"))


def parse_units(df):
    df = df.copy()
    for col in UNIT_COLUMNS:
        nums = df[col].astype("string").str.split().str[0]
        df[col] = pd.to_numeric(nums, errors="coerce").astype(float)
    return df


def prepare_features(df, art):
    df = parse_units(df).fillna(art["medians"])
    df[["engine", "seats"]] = df[["engine", "seats"]].astype(int)

    X = pd.concat([df[art["num_columns"]], art["ohe"].transform(df[art["cat_columns"]])], axis=1)
    X[art["num_columns"]] = art["scaler"].transform(X[art["num_columns"]])
    return X[art["feature_names"]]


def business_metric(y_true, y_pred):
    return np.mean(np.abs(y_pred - y_true) / y_true <= 0.1)


def format_price(value):
    return f"{value:,.0f} INR".replace(",", " ")


artifacts = load_artifacts()
categories = dict(zip(artifacts["cat_columns"], artifacts["ohe"].categories_))

st.title("Предсказание стоимости подержанного автомобиля")
st.caption(
    "Ridge-регрессия на вещественных и категориальных признаках. R² на тесте — 0.645. "
    "Данные — объявления индийского сайта CarDekho, цены указаны в индийских рупиях (INR)."
)

predict_tab, weights_tab, eda_tab = st.tabs(["Предсказание", "Веса модели", "EDA"])

with predict_tab:
    mode = st.radio("Способ ввода", ["Ввести признаки вручную", "Загрузить CSV"], horizontal=True)

    if mode == "Ввести признаки вручную":
        with st.form("manual"):
            col1, col2, col3 = st.columns(3)
            year = col1.number_input("Год выпуска", min_value=1980, max_value=2026, value=2015)
            km_driven = col1.number_input("Пробег, км", min_value=0, value=60000, step=1000)
            mileage = col1.number_input("Расход, kmpl", min_value=0.0, value=19.4, step=0.1)
            engine = col2.number_input("Объём двигателя, CC", min_value=500, value=1248, step=50)
            max_power = col2.number_input("Мощность, bhp", min_value=0.0, value=82.0, step=1.0)
            seats = col2.selectbox("Число мест", [int(s) for s in categories["seats"]], index=2)
            fuel = col3.selectbox("Топливо", categories["fuel"], index=1)
            seller_type = col3.selectbox("Продавец", categories["seller_type"], index=1)
            transmission = col3.selectbox("Коробка передач", categories["transmission"], index=1)
            owner = col3.selectbox("Владелец", categories["owner"])
            submitted = st.form_submit_button("Предсказать цену")

        if submitted:
            car = pd.DataFrame([{
                "year": year, "km_driven": km_driven, "fuel": fuel, "seller_type": seller_type,
                "transmission": transmission, "owner": owner, "mileage": mileage,
                "engine": engine, "max_power": max_power, "seats": seats,
            }])
            price = artifacts["model"].predict(prepare_features(car, artifacts))[0]
            st.metric("Предсказанная цена", format_price(price))
            if price <= 0:
                st.warning("Модель линейная и для нетипичных сочетаний признаков может выдавать отрицательную цену.")

    else:
        st.markdown(
            "CSV должен содержать столбцы: " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
            + ". Значения можно передавать как в исходных данных (`18.9 kmpl`, `1197 CC`, `82 bhp`). "
            "Если есть столбец `selling_price`, будут посчитаны метрики качества."
        )
        uploaded = st.file_uploader("CSV-файл с объектами", type="csv")

        if uploaded is not None:
            df_new = pd.read_csv(uploaded)
            missing = [c for c in REQUIRED_COLUMNS if c not in df_new.columns]

            preds = None
            if missing:
                st.error("В файле нет столбцов: " + ", ".join(missing))
            else:
                try:
                    preds = artifacts["model"].predict(prepare_features(df_new, artifacts))
                except ValueError as e:
                    st.error(f"Не удалось обработать файл: {e}")

            if preds is not None:
                result = df_new.copy()
                result["predicted_price"] = preds.round()

                if "selling_price" in result.columns:
                    y_true = result["selling_price"]
                    col1, col2 = st.columns(2)
                    col1.metric("R²", f"{r2_score(y_true, preds):.3f}")
                    col2.metric("Доля прогнозов с ошибкой ≤ 10%", f"{business_metric(y_true, preds):.1%}")
                    fig = px.scatter(result, x="selling_price", y="predicted_price", opacity=0.5,
                                     labels={"selling_price": "Реальная цена", "predicted_price": "Предсказание"})
                    max_price = y_true.max()
                    fig.add_shape(type="line", x0=0, y0=0, x1=max_price, y1=max_price, line={"dash": "dash"})
                    st.plotly_chart(fig, width="stretch")

                st.dataframe(result, width="stretch")
                st.download_button(
                    "Скачать предсказания", result.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv", mime="text/csv",
                )

with weights_tab:
    model = artifacts["model"]
    coefs = pd.DataFrame({"feature": artifacts["feature_names"], "coef": model.coef_})
    coefs["sign"] = np.where(coefs["coef"] >= 0, "повышает цену", "понижает цену")
    coefs = coefs.sort_values("coef", key=np.abs)

    st.markdown(
        "Вещественные признаки стандартизированы, поэтому их коэффициенты можно сравнивать между собой."
        "Коэффициенты OneHot-признаков показывают разницу в цене относительно удалённой базовой категории "
        "(`CNG`, `Dealer`, `Automatic`, `First Owner`, 2 места)."
    )
    st.metric("Свободный член (intercept)", format_price(model.intercept_))

    fig = px.bar(coefs, x="coef", y="feature", color="sign", orientation="h", height=650,
                 color_discrete_map={"повышает цену": "#2a9d8f", "понижает цену": "#e76f51"},
                 labels={"coef": "Коэффициент", "feature": "Признак", "sign": ""})
    st.plotly_chart(fig, width="stretch")

    with st.expander("Таблица коэффициентов"):
        st.dataframe(coefs.drop(columns="sign").sort_values("coef", key=np.abs, ascending=False),
                     width="stretch", hide_index=True)

with eda_tab:
    df_train = load_train()

    col1, col2, col3 = st.columns(3)
    col1.metric("Объектов в train", f"{len(df_train)}")
    col2.metric("Медианная цена", format_price(df_train["selling_price"].median()))
    col3.metric("Средняя цена", format_price(df_train["selling_price"].mean()))

    left, right = st.columns(2)
    with left:
        st.subheader("Распределение признака")
        hist_col = st.selectbox("Признак", ["selling_price", *NUM_COLUMNS], key="hist_col")
        st.plotly_chart(px.histogram(df_train, x=hist_col, nbins=60), width="stretch")

    with right:
        st.subheader("Зависимость цены от признака")
        scatter_col = st.selectbox("Признак", NUM_COLUMNS, index=4, key="scatter_col")
        log_price = st.checkbox("Логарифмическая шкала цены", value=True)
        fig = px.scatter(df_train, x=scatter_col, y="selling_price", opacity=0.4, log_y=log_price)
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Корреляции Пирсона")
        corr = df_train[["selling_price", *NUM_COLUMNS]].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Цена по категориям")
        box_col = st.selectbox("Категориальный признак", CAT_COLUMNS, key="box_col")
        fig = px.box(df_train, x=box_col, y="selling_price", log_y=True)
        st.plotly_chart(fig, width="stretch")
