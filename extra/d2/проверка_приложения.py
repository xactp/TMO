"""Проверить реальные действия UI без браузера: python проверка_приложения.py."""
import json
from pathlib import Path
import numpy as np
from streamlit.testing.v1 import AppTest
from ml_logic import MODEL_NAMES, train_models

ROOT = Path(__file__).resolve().parent
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
assert not at.exception
assert "result" not in at.session_state
assert len(at.dataframe) == 1  # Только фрагмент входных данных.
assert len(at.metric) == 3

at.button(key="train").click().run()
assert not at.exception
first = at.session_state["result"]
assert first["metrics"].shape == (3, 3)
assert len(first["X_train"]) == 142 and len(first["X_test"]) == 36
assert set(first["X_train"].index).isdisjoint(first["X_test"].index)
assert first["metrics"]["Ошибки"].to_list() == [1, 1, 2]
# Проверка, что StandardScaler вычислен по train, а не по всему Wine.
for name in ("KNN", "Логистическая регрессия"):
    scaler = first["models"][name].named_steps["scale"]
    assert np.allclose(scaler.mean_, first["X_train"].mean().to_numpy())

# Меняем K: старые результаты должны исчезнуть до нового обучения.
at.slider(key="k").set_value(13).run()
assert not at.exception
assert "result" not in at.session_state
assert any("Настройки изменены" in item.value for item in at.info)
at.multiselect(key="models").set_value(["KNN"]).run()
assert any("Настройки изменены" in item.value for item in at.info)
at.button(key="train").click().run()
assert not at.exception
second = at.session_state["result"]
assert second["metrics"].index.to_list() == ["KNN"]
assert second["models"]["KNN"].named_steps["model"].n_neighbors == 13
assert int(second["metrics"].loc["KNN", "Ошибки"]) == 0
assert all("Настройки изменены" not in item.value for item in at.info)

# Параметр невыбранной модели не делает метрики KNN устаревшими.
at.slider(key="depth").set_value(4).run()
assert not at.exception
assert at.session_state["result"] is second
assert all("Настройки изменены" not in item.value for item in at.info)

# Проверяем управление двумя другими параметрами и выбор подмножества методов.
at.multiselect(key="models").set_value(["Логистическая регрессия", "Дерево решений"]).run()
at.select_slider(key="c").set_value(0.1).run()
at.slider(key="depth").set_value(2).run()
assert "result" not in at.session_state
at.button(key="train").click().run()
assert not at.exception
third = at.session_state["result"]
assert third["metrics"].index.to_list() == ["Логистическая регрессия", "Дерево решений"]
assert third["models"]["Логистическая регрессия"].named_steps["model"].C == 0.1
assert third["models"]["Дерево решений"].max_depth == 2

# Пустой выбор не вызывает обучение и даёт понятную ошибку.
at.multiselect(key="models").set_value([]).run()
at.button(key="train").click().run()
assert not at.exception
assert "result" not in at.session_state
assert len(at.error) == 1
assert "Выбери хотя бы одну модель" in at.error[0].value

checks = {
    "initial_screen_without_false_results": True,
    "default_training_three_models": True,
    "train_test_disjoint_142_36": True,
    "scaler_fit_only_train": True,
    "changed_settings_clear_old_results": True,
    "second_training_k13_one_model": True,
    "c_and_depth_controls_two_models": True,
    "empty_selection_handled": True,
    "default_metrics": first["metrics"].reset_index().to_dict(orient="records"),
    "second_metrics": second["metrics"].reset_index().to_dict(orient="records"),
}
(ROOT / "проверка.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2))
print(json.dumps(checks, ensure_ascii=False, indent=2))
