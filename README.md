# Технологии машинного обучения

**Цветков Т. С. · ИУ3С-51Б · МГТУ им. Н. Э. Баумана · 2026**

В каждом PDF приведены задание, код, результаты и выводы. В ноутбуках сохранены таблицы и графики последнего расчёта. Их можно просматривать без запуска Python.

## Лабораторные работы

| № | Тема | Данные | Отчёт | Код |
|---|---|---|---|---|
| 1 | Разведочный анализ и визуализация | Wine | [PDF](labs/lab1/lab1.pdf) | [Ноутбук](labs/lab1/lab1.ipynb) |
| 2 | Обработка пропусков, кодирование и масштабирование | Titanic | [PDF](labs/lab2/lab2.pdf) | [Ноутбук](labs/lab2/lab2.ipynb) |
| 3 | Метод ближайших соседей, кросс-валидация и подбор параметров | Wine | [PDF](labs/lab3/lab3.pdf) | [Ноутбук](labs/lab3/lab3.ipynb) |
| 4 | Линейные модели, метод опорных векторов и дерево решений | Wine | [PDF](labs/lab4/lab4.pdf) | [Ноутбук](labs/lab4/lab4.ipynb) |
| 5 | Бэггинг, случайный лес и бустинг | Wine | [PDF](labs/lab5/lab5.pdf) | [Ноутбук](labs/lab5/lab5.ipynb) |
| 6 | Стекинг и многослойный персептрон | Wine | [PDF](labs/lab6/lab6.pdf) | [Ноутбук](labs/lab6/lab6.ipynb) |

## Дополнительные работы

| № | Тема | Данные | Отчёт | Код |
|---|---|---|---|---|
| Д1 | Прогноз пассажиропотока на 24 месяца | AirPassengers | [PDF](extra/d1/d1.pdf) | [Ноутбук](extra/d1/d1.ipynb) |
| Д2 | Веб-приложение для сравнения трёх классификаторов | Wine | [PDF](extra/d2/d2.pdf) | [Приложение](extra/d2/app.py) · [Модели](extra/d2/ml_logic.py) · [Ноутбук](extra/d2/d2.ipynb) |
| Д3 | Снижение размерности и кластеризация | Wine | [PDF](extra/d3/d3.pdf) | [Ноутбук](extra/d3/d3.ipynb) |

## Рубежные контроли

| № | Вариант | Задача | Отчёт | Код |
|---|---|---|---|---|
| РК1 | 18 | Стандартизация и два способа кодирования признака в Wine | [PDF](rk/rk1/rk1.pdf) | [Ноутбук](rk/rk1/rk1.ipynb) |
| РК2 | 18 | Прогноз индекса счастья на год вперёд по странам | [PDF](rk/rk2/rk2.pdf) | [Ноутбук](rk/rk2/rk2.ipynb) |

## Как повторить расчёты

Скачайте весь репозиторий и распакуйте его с сохранением структуры папок. Wine входит в scikit-learn. Файлы Titanic, AirPassengers и WHI_Inflation находятся в папках соответствующих работ.

**ЛР1–6, Д3 и РК1–2.** Из корня проекта создайте окружение Python 3.13. Команды ниже приведены для macOS.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter lab
```

В JupyterLab откройте нужный файл `.ipynb`, выберите ядро Python 3 и выполните **Kernel → Restart Kernel and Run All Cells**. Запускайте ноутбук из его папки, чтобы относительные пути к данным оставались верными.

**Д1.** Из папки `extra/d1` создайте отдельное окружение Python 3.12. В [wheels](extra/d1/wheels) находится локальная сборка gmdh 1.0.3 для Apple Silicon и macOS 26. Для других платформ требуется совместимая сборка gmdh.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install wheels/*.whl
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m nbconvert --to notebook --execute --inplace d1.ipynb
```

Команда обновляет вывод в ноутбуке. Прогнозы по месяцам сохраняются в файле `Прогнозы.csv`.

**Д2.** Из папки `extra/d2` создайте своё окружение Python 3.12 и запустите Streamlit.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.port=8512 --server.address=127.0.0.1
```

Откройте [локальное приложение](http://127.0.0.1:8512), выберите модели и нажмите **Обучить выбранные модели**. После изменения параметров повторите обучение. Для остановки нажмите Ctrl+C в терминале. На macOS после установки зависимостей также можно открыть файл `Запустить приложение.command`.

Чтобы отдельно повторить расчёты и проверки интерфейса, выполните из папки `extra/d2` следующую команду.

```bash
.venv/bin/python -m nbconvert --to notebook --execute --inplace d2.ipynb
```
