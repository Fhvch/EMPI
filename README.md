# Емпіричні методи в програмній інженерії (ЕМПІ)

Практичні роботи студента групи **ТЦР-42 Воронецького Данила**.

| Робота | Скрипти | Дані |
|---|---|---|
| ПР-1.1. Попередня обробка даних (завдання 2.1, 2.2) | `LR_1_task_1.py`, `LR_1_task_2.py` | — |
| ПР-1.2. Класифікація (завдання 2.3–2.6): логістична регресія, наївний Байєс, метрики якості, SVM | `LR_1_task_3.py` … `LR_1_task_6.py`, `utilities.py` | `data_multivar_nb.txt`, `data_metrics.csv` |
| ПР-2.1. Статистична обробка агрегованих даних: віконне та експоненціальне згладжування, вейвлет-скейлограми | `PR_2_1_window_smoothing.py`, `PR_2_1_exp_smoothing.py`, `PR_2_1_wavelet.py` | `data_series.py` |
| ПР-2.2. Екстрагування ключових слів (частотний метод, TF-IDF) | `PR_2_2_keywords.py`, `PR_2_2_word_weight.py` | `samsung.json`, `stop.txt` → `words.txt` |
| Комплексна практична робота: вплив метрик коду та Code Review на якість ПЗ | `CPR_analysis.py`, `CPR_plots.py` | `software_metrics.csv` → `empirical_analysis_plots.png` |

## Запуск

```bash
pip install -r requirements.txt
python LR_1_task_4.py
```

Усі скрипти запускаються з кореня репозиторію: дані лежать поруч зі скриптами.
