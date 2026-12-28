# Технологии машинного обучения

**Цветков Т. С.** · ИУ3С-51Б · МГТУ им. Н. Э. Баумана · 2026

| Работа | Тема | Данные | Отчёт | Код |
|:-------|:-----|:-------|:-----:|:----|
| **[ЛР 1](Lab1_EDA/)** | Разведочный анализ и визуализация | Wine | [PDF](Lab1_EDA/lab1.pdf) | [ipynb](Lab1_EDA/lab1.ipynb) |
| **[ЛР 2](Lab2_Preprocessing/)** | Пропуски, кодирование и масштабирование | Titanic | [PDF](Lab2_Preprocessing/lab2.pdf) | [ipynb](Lab2_Preprocessing/lab2.ipynb) |
| **[ЛР 3](Lab3_KNN/)** | KNN и кросс-валидация | Wine | [PDF](Lab3_KNN/lab3.pdf) | [ipynb](Lab3_KNN/lab3.ipynb) |
| **[ЛР 4](Lab4_Classification/)** | Логистическая регрессия, SVM и дерево решений | Wine | [PDF](Lab4_Classification/lab4.pdf) | [ipynb](Lab4_Classification/lab4.ipynb) |
| **[ЛР 5](Lab5_Ensembles/)** | Бэггинг и бустинг | Wine | [PDF](Lab5_Ensembles/lab5.pdf) | [ipynb](Lab5_Ensembles/lab5.ipynb) |
| **[ЛР 6](Lab6_Stacking_MLP/)** | Стекинг и нейронная сеть | Wine | [PDF](Lab6_Stacking_MLP/lab6.pdf) | [ipynb](Lab6_Stacking_MLP/lab6.ipynb) |
| **[Доп. 1](LabExtra1_TimeSeries/)** | Прогноз пассажиропотока | AirPassengers | [PDF](LabExtra1_TimeSeries/d1.pdf) | [ipynb](LabExtra1_TimeSeries/d1.ipynb) |
| **[Доп. 2](LabExtra2_Streamlit/)** | Сравнение моделей в Streamlit | Wine | [PDF](LabExtra2_Streamlit/d2.pdf) | [ipynb](LabExtra2_Streamlit/d2.ipynb) · [app.py](LabExtra2_Streamlit/app.py) |
| **[Доп. 3](LabExtra3_Clustering/)** | Снижение размерности и кластеризация | Wine | [PDF](LabExtra3_Clustering/d3.pdf) | [ipynb](LabExtra3_Clustering/d3.ipynb) |
| **[РК 1](RK1_Wine/)** | Стандартизация и кодирование признаков | Wine | [PDF](RK1_Wine/rk1.pdf) | [ipynb](RK1_Wine/rk1.ipynb) |
| **[РК 2](RK2_Happiness/)** | Прогноз индекса счастья | WHI и инфляция | [PDF](RK2_Happiness/rk2.pdf) | [ipynb](RK2_Happiness/rk2.ipynb) |

Оба рубежных контроля выполнены по **варианту 18**. В ноутбуках сохранены результаты вычислений и графики.

<details>
<summary><strong>Запуск ноутбуков и веб-приложения</strong></summary>

Скачайте репозиторий целиком через **Code → Download ZIP** и распакуйте архив. Wine входит в scikit-learn. Файлы Titanic, AirPassengers и WHI_Inflation находятся в папках соответствующих работ.

**ЛР1–6, Д3 и РК1–2.** Из корня проекта создайте окружение Python 3.13. Команды ниже приведены для macOS.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter lab
```

В JupyterLab откройте нужный файл `.ipynb`, выберите ядро Python 3 и выполните **Kernel → Restart Kernel and Run All Cells**. Запускайте ноутбук из его папки, чтобы относительные пути к данным оставались верными.

**Д1.** Из папки `LabExtra1_TimeSeries` создайте отдельное окружение Python 3.12. В [wheels](LabExtra1_TimeSeries/wheels) находится локальная сборка gmdh 1.0.3 для Apple Silicon и macOS 26. Для других платформ требуется совместимая сборка gmdh.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install wheels/*.whl
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m nbconvert --to notebook --execute --inplace d1.ipynb
```

Команда обновляет вывод в ноутбуке. Прогнозы по месяцам сохраняются в файле `Прогнозы.csv`.

**Д2.** Из папки `LabExtra2_Streamlit` создайте своё окружение Python 3.12 и запустите Streamlit.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.port=8512 --server.address=127.0.0.1
```

Откройте `http://127.0.0.1:8512`, выберите модели и нажмите **Обучить выбранные модели**. После изменения параметров повторите обучение. Для остановки нажмите Ctrl+C в терминале. На macOS после установки зависимостей также можно открыть файл `Запустить приложение.command`.

Проверка интерфейса и повторный расчёт из той же папки

```bash
.venv/bin/python -m nbconvert --to notebook --execute --inplace d2.ipynb
```

</details>
