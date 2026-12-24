import os
import pandas as pd
import streamlit as st
from model import predict_stress, train_model

st.set_page_config(
    page_title="Employees stress level",
    layout="wide",
)

def get_image(local_path: str, fallback_url: str) -> str:
    return local_path if os.path.exists(local_path) else fallback_url

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        margin-bottom: 15px;
        text-align: center;
    }
    .result-card {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
        margin-bottom: 15px;
    }
    img {
        border-radius: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_data_and_model():
    return train_model("train.csv")

try:
    model, df, accuracy = load_data_and_model()
except FileNotFoundError:
    st.error("Файл train.csv не найден. Положите его в папку PythonProject1.")
    st.stop()

# БОКОВАЯ ПАНЕЛЬ С КОНТРОЛАМИ
st.sidebar.image(
    get_image("sidebar.jpg", "https://unsplash.com"),
    width="stretch",
)
st.sidebar.header("🎛️ Настройка параметров")
st.sidebar.write("Перемещайте ползунки — прогноз обновится мгновенно:")

working_hours = st.sidebar.slider(
    "⏰ Количество рабочих часов в день",
    min_value=4.0,
    max_value=14.0,
    value=8.0,
    step=0.5,
)

work_formats = sorted(df["Work_From"].dropna().unique().tolist())
work_from = st.sidebar.selectbox(
    "🏢 Формат работы",
    options=work_formats,
)

work_pressure = st.sidebar.select_slider(
    "🔥 Рабочее давление",
    options=[1, 2, 3, 4, 5],
    value=3,
)

sleeping_habit = st.sidebar.select_slider(
    "😴 Качество сна",
    options=[1, 2, 3, 4, 5],
    value=3,
)


# ШАПКА САЙТА
st.markdown(
    """
    <div class="main-header">
        <h1>Прогноз уровня стресса сотрудников</h1>
        <p>Интерактивная система машинного обучения для оценки выгорания и баланса работы и отдыха</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# МГНОВЕННЫЙ РАСЧЕТ ПРОГНОЗА ---
stress_num, proba_dict = predict_stress(
    model=model,
    working_hours=working_hours,
    work_from=work_from,
    work_pressure=work_pressure,
    sleeping_habit=sleeping_habit,
)

if stress_num in (1, 2):
    level_label = f"{stress_num} из 5 (Низкий)"
    bg_color = "#d4edda"
    text_color = "#155724"
    status_photo = get_image("low.jpg", "https://unsplash.com")
    advice = "Отличный баланс! Текущий режим работы и сна помогает сохранять спокойствие и продуктивность."
elif stress_num == 3:
    level_label = f"{stress_num} из 5 (Умеренный)"
    bg_color = "#fff3cd"
    text_color = "#856404"
    status_photo = get_image("medium.jpg", "https://unsplash.com")
    advice = "Умеренный уровень стресса. Следите за переработками и регулярно делайте перерывы."
else:
    level_label = f"{stress_num} из 5 (Высокий)"
    bg_color = "#f8d7da"
    text_color = "#721c24"
    status_photo = get_image("high.jpg", "https://unsplash.com")
    advice = "Высокий риск выгорания! Рекомендуется снизить рабочую нагрузку и наладить режим сна."

# --- ВКЛАДКИ ---
tab1, tab2 = st.tabs(["🔮 Интерактивный прогноз", "📊 Аналитика датасета"])

with tab1:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Часов в день", f"{working_hours} ч", delta=f"{working_hours - 8.0:+.1f} ч от нормы", delta_color="inverse")
    m2.metric("Формат", work_from)
    m3.metric("Давление", f"{work_pressure} / 5")
    m4.metric("Качество сна", f"{sleeping_habit} / 5")

    st.divider()

    res_col1, res_col2 = st.columns([1.2, 1])

    with res_col1:
        st.markdown(
            f"""
            <div class="result-card" style="background-color: {bg_color}; color: {text_color};">
                Прогнозируемый уровень стресса
                {level_label}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(f"💡 **Рекомендация:** {advice}")

        st.subheader("Распределение вероятностей модели")
        proba_df = pd.DataFrame(
            {
                "Уровень стресса": [str(k) for k in sorted(proba_dict.keys())],
                "Вероятность (%)": [round(proba_dict[k] * 100, 1) for k in sorted(proba_dict.keys())],
            }
        ).set_index("Уровень стресса")
        st.bar_chart(proba_df, color="#4b6cb7")

    with res_col2:
        st.image(status_photo, caption=f"Визуализация состояния: {level_label}", width="stretch")

with tab2:
    st.subheader("Обзор исходных данных")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Распределение сотрудников по уровням стресса**")
        st.bar_chart(df["Stress_Level"].value_counts().sort_index(), color="#2ecc71")
    with c2:
        st.write("**Среднее количество рабочих часов по форматам работы**")
        avg_hours = df.groupby("Work_From")["Avg_Working_Hours_Per_Day"].mean()
        st.bar_chart(avg_hours, color="#e67e22")

    with st.expander("Посмотреть первые 10 строк таблицы данных"):
        st.dataframe(df.head(10), width="stretch")


