# Емпіричні методи в програмній інженерії (ЕМПІ)

Практичні роботи студента групи **ТЦР-42 Воронецького Данила**.

| Папка | Робота | Що запускати |
|---|---|---|
| `PR-1.1_Poperednia_obrobka` | ПР-1.1. Попередня обробка даних (завдання 2.1, 2.2) | `LR_1_task_1.py`, `LR_1_task_2.py` |
| `PR-1.2_Klasyfikatsiia` | ПР-1.2. Класифікація (завдання 2.3–2.6): логістична регресія, наївний Байєс, метрики якості, SVM | `LR_1_task_3.py` … `LR_1_task_6.py` |
| `PR-2.1_Statystychna_obrobka` | ПР-2.1. Статистична обробка агрегованих даних: віконне та експоненціальне згладжування, вейвлет-скейлограми | `PR_2_1_window_smoothing.py`, `PR_2_1_exp_smoothing.py`, `PR_2_1_wavelet.py` |
| `PR-2.2_Ekstrahuvannia_kliuchovykh_sliv` | ПР-2.2. Екстрагування ключових слів з документів Elasticsearch (частотний метод, TF-IDF) | `PR_2_2_keywords.py`, `PR_2_2_word_weight.py` |
| `KPR_Empirychnyi_analiz` | Комплексна практична робота: емпіричний аналіз впливу метрик коду та Code Review на якість ПЗ | `CPR_analysis.py`, `CPR_plots.py` |

## Запуск

```bash
pip install -r requirements.txt
cd PR-1.2_Klasyfikatsiia
python LR_1_task_4.py
```

Кожен скрипт запускається з власної папки: дані (`.txt`, `.csv`, `.json`) лежать поруч зі скриптами.
