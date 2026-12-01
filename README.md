# fastapi-model-serving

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