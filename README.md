# fastapi-model-serving

## Цель проекта

Churn Service — REST API для прогнозирования вероятности оттока клиентов посредством машинного обучения.
Сервис позволяет анализировать клиентские данные, обучать классификаторы, оценивать качество моделей и выполнять одиночные и пакетные предсказания.
Сервис работает на основе табличных данных. Для обучения модели используется искусственно сгенерированный датасет в файле churn_dataset.csv

## Описание датасета

Датасет расположен в `data/churn_dataset.csv`.


| Признак              | Тип   | Описание                                                   |
| -------------------- | ----- | ---------------------------------------------------------- |
| `monthly_fee`        | float | Ежемесячная стоимость обслуживания                         |
| `usage_hours`        | float | Количество часов использования сервиса                     |
| `support_requests`   | int   | Количество обращений в поддержку                           |
| `account_age_months` | int   | Возраст аккаунта в месяцах                                 |
| `failed_payments`    | int   | Количество неуспешных платежей                             |
| `region`             | str   | Регион клиента                                             |
| `device_type`        | str   | Тип используемого устройства                               |
| `payment_method`     | str   | Способ оплаты                                              |
| `autopay_enabled`    | int   | Наличие автоматической оплаты: 0 или 1                     |
| `churn`              | int   | Целевая переменная: 0 — клиент остаётся, 1 — клиент уходит |


## Локальный запуск

Загрузка и установка зависимостей

```
git clone https://github.com/aarghument/fastapi-model-serving.git
cd fastapi-model-serving
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

```

Из корневой директории проекта выполните:

```
python -m uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload --log-config src/log_config.yaml

```
## Запуск через Docker

Сборка Docker-образа
```
docker build -t model-serving:latest .
```

Запуск контейнера 

```
docker run -d --name model-serving -p 8000:8000 -v checkpoints:/app/checkpoints model-serving:latest
```

## Обучение модели

`POST /model/train`

Пример тела запроса:

```json
{
    "model_type": "logreg",
    "hyperparameters": {
        "max_iter": 1000,
        "random_state": 42
    }
}
```

После успешного обучения модель сохраняется в `checkpoints/` и сразу становится доступна для прогнозирования.

## Прогнозирование

`POST /predict`

Пример тела запроса для одного клиента:

```json
{
    "monthly_fee": 79.99,
    "usage_hours": 12.5,
    "support_requests": 5,
    "account_age_months": 8,
    "failed_payments": 3,
    "region": "Europe",
    "device_type": "mobile",
    "payment_method": "credit_card",
    "autopay_enabled": 0
}
```

Пример ответа:

```json
[
    {
        "churn_class": 1,
        "probabilities": {
            "0": 0.27,
            "1": 0.73
        }
    }
]
```

Для прогнозирования оттока для нескольких клиенттов необходимо передать массив объектов с признаками.