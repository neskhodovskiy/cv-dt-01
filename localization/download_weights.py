"""Завантажує ваги всіх моделей L0 і L1 у кеш (HF_HOME, TORCH_HOME), щоб демо далі працювало без інтернету.

    python -m localization.download_weights

Docker-образ викликає це під час збирання, тож контейнер на захисті інтернету не потребує.
"""
from .pipeline import Localizer


if __name__ == "__main__":
    loc = Localizer(("L0", "L1")).load()
    print("Ваги завантажено:", loc.prep)
