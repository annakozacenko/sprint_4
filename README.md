# Нейросеть для предсказания калорийности блюд

Мультимодальная нейросеть, предсказывающая калорийность блюда по фотографии и списку ингредиентов.

## Результат

| Метрика | Значение |
|---------|----------|
| Финальный MAE (test) | **47.32 ккал** |
| Целевой MAE < 50 | ✓ ДОСТИГНУТ |

## Архитектура модели

Мультимодальная сеть с двумя энкодерами:

- **Текстовый энкодер** — `bert-base-uncased`
- **Визуальный энкодер** — `EfficientNet-B0` (через `timm`)
- **Fusion** — конкатенация проекций обоих энкодеров в пространство 256 dim
- **Регрессионная голова** — Linear → LayerNorm → ReLU → Dropout → Linear → 1 выход
[Изображение] → EfficientNet-B0 → projection(256) ┐
├→ concat(512) → classifier → калории
[Ингредиенты] → BERT → projection(256) ┘



## Ключевые решения

- **log1p-нормализация** таргета — калории имеют правосторонний скос, лог сглаживает распределение
- **ReduceLROnPlateau** — снижение LR в 2× при отсутствии улучшений 3 эпохи подряд
- **HuberLoss(delta=50)** — устойчивость к выбросам по сравнению с L1
- **Аугментации** — Affine, HorizontalFlip, RandomBrightnessContrast, GaussNoise
- **Раздельные LR**: text=1e-5, image=1e-4, classifier=1e-3

## Структура репозитория
├── data/
│ ├── dish.csv
│ ├── ingredients.csv
│ └── images/
│ └── {dish_id}/
│ └── rgb.png
├── models/
│ └── best_model.pth
├── scripts/
│ ├── dataset.py # датасет, аугментации, DataLoader
│ ├── utils.py # модель, обучение, валидация
│ └── config.py # конфигурация
├── notebook.ipynb # EDA + запуск обучения + инференс
└── README.md


## Воспроизведение результатов

```python
from scripts.utils import CaloriePredictionModel, train
from scripts.dataset import create_dataloaders
from scripts.config import Config

config = Config()
train_loader, test_loader = create_dataloaders(dish_df_processed, config)

model = CaloriePredictionModel(
    text_model_name=config.TEXT_MODEL_NAME,
    image_model_name=config.IMAGE_MODEL_NAME,
    embedding_dim=config.EMBEDDING_DIM,
)

best_mae = train(model, train_loader, test_loader, config)
```

## Анализ ошибок

Сложнее всего модели даются блюда где:

- **Маленькая порция высококалорийных продуктов** (орехи, выпечка) — модель не знает граммовку
- **Несоответствие текста и фото** — возможные ошибки разметки в датасете
- **Длинный список ингредиентов** — токенайзер обрезает до 128 токенов, хвост теряется
- **Одинаковые ингредиенты, разные пропорции** — текст не несёт информацию о соотношении компонентов