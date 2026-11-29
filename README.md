# Дослідження зіставлення зображень

## 1. Клонування репозиторію

```sh
git clone https://github.com/neskhodovskiy/cv-dt-01.git
cd cv-dt-01
```

## 2. Підготовка датасету

```sh
python3.11 runpod/prepare_dataset.py
# Або інша адреса:
python3.11 runpod/prepare_dataset.py --dataset-url https://example.com/dataset.zip
```

Зображення зберігаються в `dataset/queries/` та `dataset/candidates/` і не додаються до Git. Архів містить 500 запитів і 5000 кандидатів.

Скрипт завантажує `dataset.zip`, розпаковує зображення та записує адресу, розмір, SHA-256 і час підготовки в `dataset/metadata.json`. Якщо датасет підготовлено вручну без цього файлу, відповідні показники у звіті будуть невідомими.

## 3. Запуск ноутбука

Приклад для Intel Mac (Python 3.11):

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-intel-mac.txt jupyter
jupyter notebook image_matching_research.ipynb
```

Для Apple Silicon або Windows використовуйте відповідно `requirements-apple-silicon.txt` або `requirements-windows.txt` (у Windows активація: `.venv\Scripts\activate`). Запустіть усі комірки послідовно. За замовчуванням оцінюються перші 100 запитів; для швидкої перевірки встановіть `LIMIT = 5`.

Для GPU на RunPod див. [інструкцію](runpod/README.md); датасет завантажується автоматично.

Після прогону `results.json` та `results_report.html` містять параметри датасету, часові показники методів та тривалість прогону.

Top-1, Top-3, Top-5 і MRR обчислюються як математичні сподівання за рівноймовірних перестановок кандидатів з однаковим балом. Початковий порядок кандидатів не впливає на метрики. Для кожного запиту зберігаються очікуваний ранг `rank`, межі `rank_min` і `rank_max` та окремі очікувані метрики. Результати попередніх прогонів потрібно оновити.

На етапі 4 для кожного методу та запиту вибирається один відтворюваний цілий ранг із меж нічиєї за фіксованим `SEED`. Тому пропуски та відновлення є цілими кількостями запитів, а відсотки в дужках у звіті розраховані від усіх оцінених запитів.

Альтернативну адресу можна вказати параметром:

```sh
python3 runpod/runpod_research.py --dataset-url https://example.com/dataset.zip
```
