# Краткая инструкция по развертыванию

## Быстрый старт на сервере

### 1. Скопируйте код на сервер (БЕЗ тяжелых файлов)

**Вариант A: rsync (рекомендуется)**
```bash
rsync -avz \
  --exclude='.git' \
  --exclude='data/prod_data*' \
  --exclude='data/test_data' \
  --exclude='*.csv' \
  --exclude='*.pkl' \
  --exclude='*.zip' \
  --exclude='models/*.joblib' \
  --exclude='models/*.pkl' \
  --exclude='__pycache__' \
  --exclude='.venv' \
  . user@server:/opt/dating-ml/
```

**Вариант B: git archive**
```bash
git archive --format=tar --prefix=dating-ml/ HEAD | \
  ssh user@server "tar xf - -C /opt/"
```

**Вариант C: вручную**
```bash
scp Dockerfile docker-compose.yml .dockerignore pyproject.toml uv.lock user@server:/opt/dating-ml/
scp -r src/ user@server:/opt/dating-ml/src/
scp README.md ML_README.md DEPLOY.md QUICKSTART.md user@server:/opt/dating-ml/
```

### 2. Скопируйте модели и данные (только необходимое)

```bash
# Модели (~1GB) - обязательно
scp models/*.joblib user@server:/opt/dating-ml/models/

# Данные для работы (~1.2GB) - обязательно
scp data/user_features.csv data/user_clusters.csv user@server:/opt/dating-ml/data/
scp data/final_eda_report.txt user@server:/opt/dating-ml/data/

# НЕ копируйте (уже есть на сервере из EDA):
# - data/prod_data*/ (исходные транзакции ~20GB)
# - data/*.pkl (промежуточные файлы)
# - data/*.zip (архивы)
```

### 3. На сервере: сборка и запуск

```bash
cd /opt/dating-ml

# Сборка
docker-compose build

# Запуск
docker-compose up -d

# Проверка
docker-compose logs -f
```

---

## Проверка работы

```bash
# Статус
docker-compose ps

# Тесты
docker-compose run --rm ml-service uv run python src/tests.py

# Демо
docker-compose run --rm ml-service uv run python src/ml_service.py
```

---

## Если нет Docker Compose

```bash
# Сборка образа
docker build -t dating-ml-service .

# Запуск
docker run -d \
  --name dating-ml \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/data:/app/data:ro \
  dating-ml-service
```

---

## API (если добавите FastAPI)

Создайте `src/api.py`:

```python
from fastapi import FastAPI
from ml_service import init_ml_service

app = FastAPI()
service = init_ml_service()

@app.get("/health")
def health():
    return service.health_check()

@app.get("/recommendations/{user_id}")
def recommendations(user_id: str, limit: int = 10):
    recs = service.get_recommendations(user_id, limit)
    return [r.to_dict() for r in recs]
```

Запуск:
```bash
docker-compose up -d ml-api
# или
uv run python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

---

## Troubleshooting

### Ошибка: "No such file or directory: models/cluster_model.joblib"

```bash
# Проверьте файлы
ls -la models/

# Скопируйте если нужно
scp models/*.joblib user@server:/opt/dating-ml/models/
```

### Ошибка: "MemoryError"

```bash
# Увеличьте память в docker-compose.yml
deploy:
  resources:
    limits:
      memory: 8G
```

### Контейнер не запускается

```bash
# Логи
docker-compose logs ml-service

# Пересборка
docker-compose build --no-cache
docker-compose up -d --force-recreate
```

---

## Полная документация

См. [DEPLOY.md](DEPLOY.md) для подробной инструкции включая:
- CI/CD интеграцию
- Скрипты автоматизации
- Production конфигурацию
- Мониторинг и логирование
- Бэкапы
