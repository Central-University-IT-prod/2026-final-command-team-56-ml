# GitLab CI/CD и деплой на VPS

Этот проект настроен на автоматический деплой на VPS через `GitLab CI/CD` и `docker compose`.

Триггер деплоя:
- merge любой рабочей ветки в `master`
- после merge GitLab создает push pipeline для `master`
- этот pipeline синхронизирует код на VPS, пересобирает образы и перезапускает сервисы

Прямой push в `master` должен быть запрещен на уровне GitLab branch protection.

---

## Как работает деплой

Pipeline делает следующее:
1. Проверяет, что Python-файлы компилируются и deploy-скрипт валиден.
2. Проверяет наличие и доступность `DVC`.
3. По SSH подключается к VPS.
4. Через `rsync` обновляет код в `/home/ubuntu/true-true-ml`.
5. Не трогает содержимое проекта на сервере и использует его как bind-mount для контейнера.
6. Выполняет `docker compose build --pull`.
7. Выполняет restart production-стека.
8. Проверяет `http://127.0.0.1:8000/health`.

Важно:
- `ml-api` входит в production-стек по умолчанию
- `mlflow-ui` также входит в стек и публикуется на порту `5000`
- контейнер использует код и артефакты напрямую из каталога проекта на VPS через bind-mount `.:/app`
- в контейнер также пробрасываются `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME` и `MLFLOW_ARTIFACT_ROOT`
- для MLflow используется отдельный docker volume `mlflow-data`, где лежат SQLite DB и артефакты

---

## Что уже ожидается на VPS

На сервере должны существовать:
- путь проекта: `/home/ubuntu/true-true-ml`
- установленный `docker`
- установленный `docker compose` или `docker-compose`
- runtime-артефакты в `data/` и `models/`

Права на Docker:
- пользователь деплоя должен иметь доступ к Docker socket
- лучший вариант: добавить `ubuntu` в группу `docker`
- допустимый fallback: passwordless `sudo` для `docker` и `docker-compose`

Важно:
- CI/CD не копирует `data/` и `models/`
- эти каталоги специально исключены из синхронизации, чтобы не перетаскивать большие файлы при каждом деплое

Для запуска сервиса на VPS должны быть доступны как минимум:
- `data/user_features.csv`
- `data/user_clusters.csv`
- `models/cluster_model.joblib`
- `models/recommender.joblib`

Если на VPS сейчас лежат только zip-архивы, сервис не поднимется, пока вы не распакуете и не подготовите runtime-файлы.

---

## Файлы CI/CD

В репозитории добавлены:
- [.gitlab-ci.yml](.gitlab-ci.yml) — pipeline GitLab
- [scripts/deploy_vps.sh](scripts/deploy_vps.sh) — удаленный deploy-скрипт
- [docker-compose.yml](docker-compose.yml) — runtime-стек
- [Dockerfile](Dockerfile) — сборка образа
- [dvc.yaml](dvc.yaml) — DVC pipeline для offline ML-артефактов

Дополнительно:
- `.dockerignore` по-прежнему не отправляет тяжелые `data/` и `models/` в build context
- контейнер получает их из каталога проекта на VPS через bind-mount
- `DVC` используется для версионирования offline ML-артефактов и стадий их сборки

---

## DVC Workflow

В проекте используется `DVC` для offline артефактов:
- `data/user_features.csv`
- `data/user_clusters.csv`
- `models/feature_extractor.joblib`
- `models/cluster_model.joblib`
- `models/recommender.joblib`
- `models/ranking_model.joblib`

Базовые команды:

```bash
uv sync --group dev
uv run dvc status
uv run dvc repro
```

Если настроен DVC remote, можно использовать:

```bash
uv run dvc pull
uv run dvc push
```

Важно:
- `data/online_feedback.joblib` не должен идти в DVC, это онлайн-состояние рантайма
- не обновляйте `data/user_features.csv`, `data/user_clusters.csv` и `models/*.joblib` вручную мимо DVC workflow

---

## GitLab Variables

В `GitLab -> Settings -> CI/CD -> Variables` нужно добавить:

- `SSH_PRIVATE_KEY`
  содержимое приватного SSH-ключа для входа на VPS
- `DEPLOY_HOST`
  IP или DNS VPS
  пример: `178.154.219.142`
- `DEPLOY_USER`
  пользователь на VPS
  пример: `ubuntu`
- `DEPLOY_PATH`
  путь проекта на VPS
  значение: `/home/ubuntu/true-true-ml`

Опционально можно добавить:
- `DEPLOY_PORT`
  по умолчанию `22`
- `COMPOSE_FILE`
  по умолчанию `docker-compose.yml`
- `HEALTHCHECK_URL`
  по умолчанию `http://127.0.0.1:8000/health`
- `MLFLOW_TRACKING_URI`
  по умолчанию `sqlite:////mlflow/mlflow.db`
- `MLFLOW_EXPERIMENT_NAME`
  по умолчанию `dating-ml`
- `MLFLOW_ARTIFACT_ROOT`
  по умолчанию `file:/mlflow/artifacts`

Рекомендуемые флаги для `SSH_PRIVATE_KEY`:
- `Masked`
- `Protected`

---

## Защита ветки master

Запрет прямого push в `master` делается не в pipeline, а в настройках GitLab.

Нужно включить:

`Settings -> Repository -> Protected branches`

Для ветки `master`:
- `Allowed to push`: `No one`
- `Allowed to merge`: команда, которая имеет право мержить

Рекомендуется также включить:
- merge только через Merge Request
- требование успешного pipeline перед merge
- при необходимости approvals

Итог:
- разработка идет в feature-ветках
- merge request попадает в `master`
- после merge автоматически стартует deploy pipeline

---

## Первый запуск на VPS

Один раз на сервере нужно подготовить директорию:

```bash
mkdir -p /home/ubuntu/true-true-ml
mkdir -p /home/ubuntu/true-true-ml/data
mkdir -p /home/ubuntu/true-true-ml/models
```

Если код уже скопирован, достаточно убедиться, что в директории есть:

```bash
cd /home/ubuntu/true-true-ml
docker compose version
docker version
ls -lah data
ls -lah models
```

---

## Что делает pipeline при merge в master

Сценарий:

1. Вы пушите изменения в feature-ветку.
2. Создаете Merge Request в `master`.
3. GitLab запускает `validate` job.
4. После merge в `master` GitLab запускает `deploy_production`.
5. Код синхронизируется на VPS.
6. На VPS пересобирается и перезапускается стек.

---

## Ручная проверка после деплоя

На VPS:

```bash
cd /home/ubuntu/true-true-ml
docker compose ps
docker compose logs -f ml-api
curl http://127.0.0.1:8000/health
```

Проверка API:

```bash
curl http://<VPS_IP>:8000/health
curl "http://<VPS_IP>:8000/recommendations/<user_id>/ids?limit=10"
```

Проверка MLflow UI:

```bash
curl http://<VPS_IP>:5000
```

---

## Что важно понимать

Этот CI/CD контур обновляет код и пересобирает контейнеры, но не решает автоматически:
- распаковку новых zip-архивов с данными
- генерацию `user_features.csv`
- генерацию `user_clusters.csv`
- обучение и выкладку новых моделей

Если вы захотите автоматизировать и это, следующим шагом нужно будет добавить отдельный offline pipeline для:
- подготовки данных
- feature engineering
- обучения моделей
- выкладки артефактов в `data/` и `models/`

Офлайн-обучение теперь пишет run'ы в `MLflow`. На VPS tracking backend и артефакты лежат в docker volume `mlflow-data`.

Если нужно посмотреть SQLite DB/артефакты внутри контейнера:

```bash
docker volume inspect true-true-ml_mlflow-data
```

Поднять UI можно так:

```bash
cd /home/ubuntu/true-true-ml
docker compose exec ml-api \
  uv run mlflow ui \
  --backend-store-uri sqlite:////mlflow/mlflow.db \
  --host 0.0.0.0 --port 5000
```

---

## Troubleshooting

### Pipeline подключился по SSH, но deploy не стартует

Проверьте:

```bash
docker --version
docker compose version
```

### Контейнеры не поднимаются после deploy

Проверьте:

```bash
cd /home/ubuntu/true-true-ml
docker compose logs --tail=200
```

### Ошибка про отсутствующие модели или признаки

Проверьте наличие файлов:

```bash
ls -lah /home/ubuntu/true-true-ml/data
ls -lah /home/ubuntu/true-true-ml/models
```

### Health check не проходит

Проверьте:

```bash
curl http://127.0.0.1:8000/health
docker compose logs -f ml-api
```
