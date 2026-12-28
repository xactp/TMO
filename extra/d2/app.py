"""Локальное учебное приложение. Запуск: streamlit run app.py."""
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay
from ml_logic import MODEL_NAMES, load_data, train_models

st.set_page_config(page_title="Wine — модели ML", page_icon="🍇", layout="wide")
st.title("Wine: сравнение моделей")
st.write("Определяем класс вина по 13 химическим измерениям. Выбери модели, "
         "задай параметры и запусти обучение.")

with st.sidebar:
    st.header("Настройки")
    selected = st.multiselect("Модели", MODEL_NAMES, default=list(MODEL_NAMES), key="models")
    k = st.slider("KNN: число соседей K", 1, 25, 5, key="k",
                  help="Класс определяется голосованием K ближайших обучающих объектов.")
    c = st.select_slider("Регрессия: параметр C", options=[0.01, 0.1, 1.0, 10.0],
                         value=1.0, key="c",
                         help="Логистическая регрессия здесь классифицирует. Чем меньше C, тем сильнее регуляризация коэффициентов.")
    depth = st.slider("Дерево: максимальная глубина", 1, 8, 3, key="depth",
                      help="Максимальное число проверок на пути от корня до листа.")
    st.caption("Одинаковое разделение: random_state=42, stratify=y. "
               "Масштабирование обучается только на train.")

X, y = load_data()
columns = st.columns(3)
for column, label, value in zip(columns, ["Образцов Wine", "Обучение: train", "Проверка: test"], [178, 142, 36]):
    column.metric(label, value)

with st.expander("Данные: первые пять строк и описание", expanded=False):
    st.write("Каждая строка — образец вина. target — известный класс 0, 1 или 2. "
             "В обучении используются все 13 измерений; ниже только три для наглядности.")
    preview = X[["alcohol", "flavanoids", "proline"]].head().copy()
    preview["target"] = y.head()
    st.dataframe(preview, width="stretch")
    st.caption("alcohol — показатель алкоголя; flavanoids — флавоноиды; "
               "proline — пролин. Коды классов не задают порядок качества вина.")

parameter_values = {
    "KNN": k,
    "Логистическая регрессия": c,
    "Дерево решений": depth,
}
configuration = tuple((name, parameter_values[name]) for name in selected)
previous = st.session_state.get("trained_config")
if previous is not None and previous != configuration:
    st.session_state.pop("result", None)

if st.button("Обучить выбранные модели", type="primary", key="train"):
    if not selected:
        st.error("Выбери хотя бы одну модель в настройках.")
    else:
        with st.spinner("Обучаем модели на 142 объектах…"):
            st.session_state["result"] = train_models(selected, k=k, c=c, depth=depth)
            st.session_state["trained_config"] = configuration

result = st.session_state.get("result")
if result is None:
    if previous is not None:
        st.info("Настройки изменены. Нажми «Обучить выбранные модели», чтобы получить новые результаты.")
    st.write("Результаты появятся после обучения. Проверочные объекты не используются при fit.")
else:
    st.subheader("1. Качество на 36 тестовых объектах")
    parameter_labels = {
        "KNN": f"K={k}",
        "Логистическая регрессия": f"C={c:g}",
        "Дерево решений": f"глубина дерева ≤ {depth}",
    }
    st.caption("Этот запуск: " + "; ".join(parameter_labels[name] for name in selected) + ".")
    st.dataframe(result["metrics"].round(4), width="stretch")
    st.write("Accuracy — доля верных ответов. Precision показывает долю верных "
             "среди прогнозов класса, recall — долю найденных объектов класса. "
             "F1 объединяет precision и recall; F1-macro усредняет F1 трёх классов с равными весами.")
    for name, row in result["metrics"].iterrows():
        correct = len(result["y_test"]) - int(row["Ошибки"])
        st.write(f"**{name}:** {correct} верных ответов из 36, ошибок — {int(row['Ошибки'])}.")

    st.subheader("2. Сравнение моделей" if len(selected) > 1 else "2. Метрики модели")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    result["metrics"][["Accuracy", "F1-macro"]].plot.barh(
        ax=ax, color=["#245b8a", "#8fb7d1"], xlim=(0, 1.05)
    )
    ax.set_xlabel("Значение метрики")
    ax.set_ylabel("")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("По вертикали — модели, по горизонтали — метрики. Более длинный столбец "
               "означает большее значение.")
    if len(selected) > 1:
        st.caption("Разница Accuracy около 0,0278 — один объект из 36.")

    st.subheader("3. Какие классы перепутаны")
    graph_columns = st.columns(len(result["predictions"]))
    for column, (name, predicted) in zip(graph_columns, result["predictions"].items()):
        with column:
            fig, ax = plt.subplots(figsize=(3.8, 3.5))
            ConfusionMatrixDisplay.from_predictions(
                result["y_test"], predicted, labels=[0, 1, 2],
                display_labels=[0, 1, 2], colorbar=False, ax=ax, cmap="Blues"
            )
            ax.set_title(name, fontsize=11)
            ax.set_xlabel("Предсказанный класс")
            ax.set_ylabel("Настоящий класс")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    st.caption("Строки — настоящие классы, столбцы — прогнозы. Диагональ — правильные ответы. "
               "Число в клетке — количество объектов; сумма всех клеток каждой матрицы равна 36.")

    with st.expander("Прогнозы первых восьми объектов test"):
        examples = pd.DataFrame({"Настоящий класс": result["y_test"]})
        for name, predicted in result["predictions"].items():
            examples[name] = predicted
        st.dataframe(examples.head(8), width="stretch")
        st.caption("Слева исходные индексы строк. Это отложенные объекты, а не train.")
    st.info("Это учебное сравнение на одном небольшом test. Если многократно выбирать параметры "
            "по его результатам, он становится валидационным; для независимой итоговой оценки нужен новый test.")
