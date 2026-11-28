# Дослідження зіставлення зображень

## 1. Клонування репозиторію

```sh
git clone https://github.com/neskhodovskiy/cv-dt-01.git
cd cv-dt-01
```

## 2. Підготовка датасету

```sh
python3.11 run/prepare_dataset.py
# Або інша адреса:
python3.11 run/prepare_dataset.py --dataset-url https://example.com/dataset.zip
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

Для GPU на RunPod див. [інструкцію](run/README.md); датасет завантажується автоматично.

Після прогону `results.json` та `results_report.html` містять параметри датасету, часові показники методів та тривалість прогону.

Альтернативну адресу можна вказати параметром:

```sh
python3 run/runpod_research.py --dataset-url https://example.com/dataset.zip
```
