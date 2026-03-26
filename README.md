# true-true-ml

ML-компонент и API рекомендаций для дейтинг-сервиса, который использует агрегированные транзакционные и поведенческие сигналы для подбора кандидатов, объяснения совместимости и накопления feedback для последующего переобучения.

README написан как инженерное описание решения под критерии оценки: главный сценарий, границы MVP, валидация, эксплуатация, интеграция и ограничения.

## 1. Главный сценарий

Критический путь решения:

1. Пользователь получает персональную выдачу кандидатов.
2. ML-компонент ранжирует кандидатов на основе lifestyle-профиля, временных паттернов, similarity по категориям трат и backend interaction history.
3. Сервис возвращает не только список ID, но и безопасное объяснение, почему кандидат оказался высоко.
4. Backend отправляет обратно ключевые события: `impression`, `like`, `dislike`, `match`, `chat_start`, `reply`, `block`, `report`.
5. Эти события используются:
   - онлайн, чтобы скорректировать следующие рекомендации,
   - офлайн, чтобы дообучать модель ранжирования.

Главная ценность MVP:
- снизить долю случайных совпадений;
- сделать выдачу объяснимой;
- встроить ML не как демо-скрипт, а как рабочий компонент общего сценария.

## 2. Что входит в MVP

В первой версии реализовано:
- offline feature engineering по транзакционным данным;
- кластеризация пользователей;
- retrieval кандидатов по nearest neighbors;
- ranking с pairwise-признаками;
- fallback-режим, если ranker недоступен;
- online feedback по `like/dislike` и backend events;
- API для backend-интеграции;
- DVC pipeline для артефактов;
- MLflow tracking для офлайн-обучения;
- CI/CD и Docker Compose деплой.

Сознательно не включено в MVP:
- real-time online learning с обновлением весов модели на каждый свайп;
- полноценно production-grade storage для всех interaction events;
- A/B testing;
- отдельный feature store;
- сложный exploration policy уровня bandits в production;
- честная оценка на большом объеме реальных dating labels, если этих labels еще недостаточно.

## 3. Архитектура решения

### Data flow

```text
raw transactions
  -> features.py
  -> user_features.csv
  -> clustering.py
  -> user_clusters.csv + cluster_model.joblib
  -> recommender.py
  -> recommender.joblib
  -> ranking_model.py
  -> ranking_model.joblib
  -> api.py
  -> backend / frontend / mobile
```

### Online flow

```text
backend profiles + interaction events
  -> API ingestion
  -> backend_event_store + online_feedback
  -> ranking adjustments
  -> recommendations / retrain
```

### Основные компоненты

- `src/features.py`  
  Строит user-level признаки из транзакций.

- `src/clustering.py`  
  Кластеризует пользователей по поведенческим признакам.

- `src/recommender.py`  
  Строит retrieval-индекс и базовые рекомендации.

- `src/ranking_model.py`  
  Считает pairwise features, ранжирует кандидатов, применяет online feedback и backend signals.

- `src/api.py`  
  FastAPI-слой для рекомендаций, explainability, feedback и retraining.

- `src/backend_event_store.py`  
  Хранит агрегированные interaction events и backend profile state для ranking/retraining.

## 4. ML-подход

### 4.1 User profiling

Пользователь описывается агрегированными признаками:
- объем и регулярность транзакций;
- разнообразие категорий и merchants;
- временные паттерны: день, вечер, ночь, выходные;
- lifestyle-группы;
- derived scores: `routine`, `social`, `homebody`, `commuter`, `nightlife`, `exploration`.

Это дает поведенческий профиль без использования чувствительных raw-данных в ответах.

### 4.2 Candidate generation

Retrieval работает как nearest neighbors по user embeddings на базе подготовленных признаков.

Цель retrieval:
- быстро сократить корпус до ограниченного числа кандидатов;
- не перегружать ranking полным перебором пользователей.

### 4.3 Ranking

Ранжирование использует pairwise-признаки:
- similarity по категориям трат;
- similarity по времени активности;
- similarity по lifestyle-паттернам;
- similarity по merchants;
- признаки backend interaction history;
- online feedback adjustment по liked/disliked категориям.

Если обученная модель недоступна, сервис использует безопасный эвристический fallback scoring.

### 4.4 Explainability

Для каждой рекомендации могут возвращаться:
- `score_breakdown`
- `positive_factors`
- `negative_factors`
- `matched_categories`
- `matched_time_patterns`
- `matched_lifestyle_signals`
- `caution_flags`
- `top_signal_components`
- `confidence_score`
- `confidence_level`

Это сделано специально под критерий объяснимости и обработки неопределенности.

## 5. Данные и артефакты

Ключевые runtime-артефакты:
- `data/user_features.csv`
- `data/user_clusters.csv`
- `models/cluster_model.joblib`
- `models/recommender.joblib`
- `models/ranking_model.joblib`

Runtime state, который не должен версионироваться как офлайн-артефакт:
- `data/online_feedback.joblib`
- `data/backend_event_state.joblib`
- `data/backend_events.jsonl`

## 6. Контур обучения, обновления и версионирования

### DVC

Офлайн-пайплайн описан в [dvc.yaml](dvc.yaml):
- `features`
- `clustering`
- `recommender`
- `ranking`

По умолчанию offline-стадии обучения запускаются не на полном корпусе, а на ограниченной выборке:
- `ML_OFFLINE_SAMPLE_SIZE=250000`

Это сделано осознанно:
- чтобы обучение укладывалось в доступную память;
- чтобы pipeline был воспроизводимым;
- чтобы MVP можно было реально прогонять в рамках хакатона.

Базовые команды:

```bash
uv sync --group dev
uv run dvc status
uv run dvc repro
```

### MLflow

MLflow используется для трекинга офлайн-обучения:
- метрики кластеризации;
- параметры выборки;
- train/validation метрики ranking;
- артефакты моделей.

По умолчанию:
- `MLFLOW_TRACKING_URI=sqlite:////mlflow/mlflow.db` в Docker
- `MLFLOW_ARTIFACT_ROOT=file:/mlflow/artifacts`
- `MLFLOW_EXPERIMENT_NAME=dating-ml`

В `docker compose` поднимается отдельный сервис:
- `mlflow-ui` на порту `5000`

## 7. Тестирование и валидация

Текущее решение покрывает несколько слоев проверки.

### API и интеграционные тесты

Проверяются:
- health/status;
- ranking responses;
- fallback при ошибке ranker;
- backend profile ingest;
- backend events;
- online feedback endpoints;
- retrain endpoint.

Основные файлы:
- `src/test_api.py`
- `src/test_online_feedback.py`
- `src/test_backend_event_store.py`

### Quality tests для ML

Проверяются:
- качество кластеризации на separable synthetic data;
- ranking quality на synthetic supervised pairs;
- использование backend interaction labels в retrain;
- корректность sampling и runtime limits;
- негативные сценарии, например влияние block/dislike.

Основные файлы:
- `src/test_model_quality.py`
- `src/test_runtime_limits.py`

### Что важно честно сказать

Сильная сторона:
- тестируется не только happy path, но и fallback, негативные сигналы, online feedback и quality guards.

Ограничение:
- значимая часть quality validation пока опирается на synthetic или ограниченные interaction labels, а не на зрелый большой production dataset real dating outcomes.

## 8. Эксплуатация и устойчивость

### Что уже есть

- `health` и `status` endpoints;
- fallback на базовый retrieval path при проблеме ranker;
- DVC для отслеживания offline pipeline;
- MLflow для monitoring офлайн-обучения;
- Docker Compose деплой;
- GitLab CI/CD;
- отдельный `mlflow-ui`;
- memory limits в runtime.

### Что считается деградацией

Для MVP признаки деградации такие:
- ranker перестал грузиться;
- сервис ушел в fallback чаще нормы;
- офлайн-метрики качества в MLflow ухудшаются;
- response quality падает на проверочных сценариях;
- event ingestion перестает записывать feedback.

### Что еще не доведено до production-grade

- нет полноценного drift detection;
- нет alerting;
- нет отдельного хранилища событий уровня production analytics platform;
- нет строгого SLA/SLO контура.

## 9. API для backend

### Основные ручки рекомендаций

- `GET /health`
- `GET /status`
- `GET /recommendations/{user_id}`
- `GET /recommendations/{user_id}/ids`
- `POST /recommendations/ids/batch`
- `GET /match/{user_id}/{candidate_id}`

### Online feedback

- `POST /feedback/interactions`
- `GET /feedback/{user_id}`

### Backend ingestion

- `POST /backend/profiles`
- `GET /backend/profiles/{user_id}`
- `GET /backend/stats/{user_id}`
- `GET /backend/pairs/{user_id}/{candidate_id}`
- `POST /backend/events/impression`
- `POST /backend/events/swipe`
- `POST /backend/events/match`
- `POST /backend/events/chat-start`
- `POST /backend/events/reply`
- `POST /backend/events/block`
- `POST /backend/events/report`
- `POST /backend/events/batch`

### Admin

- `POST /admin/models/reload`
- `POST /admin/ranking/retrain`

## 10. Быстрый старт

### Локально

```bash
uv sync --group dev
uv run dvc repro
uv run pytest -q src/test_api.py src/test_online_feedback.py src/test_backend_event_store.py src/test_model_quality.py src/test_runtime_limits.py
uv run python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up -d --build
```

После этого:
- API: `http://localhost:8000`
- MLflow UI: `http://localhost:5000`

## 11. Что говорить на защите

### Сильные стороны решения

- ML встроен в основной сценарий, а не существует отдельно.
- Есть понятный контур `train -> artifact -> deploy -> inference -> feedback -> retrain`.
- Есть безопасные объяснения рекомендаций.
- Есть fallback и ограничения модели.
- Есть интеграция с backend events.
- Есть воспроизводимость через DVC и MLflow.

### Честные ограничения

- это сильный MVP, а не fully production recommender platform;
- offline ranking пока не полностью опирается на зрелый массив реальных dating labels;
- uncertainty уже объясняется, но еще не управляет сценарием максимально жестко;
- event storage и observability пока проще, чем в production-grade системе.

## 12. Документация

- [criteries.md](criteries.md) — критерии оценки
- [contecst.md](contecst.md) — контекст кейса
- [DEPLOY.md](DEPLOY.md) — деплой и CI/CD
- [ML_README.md](ML_README.md) — расширенное описание ML-части
