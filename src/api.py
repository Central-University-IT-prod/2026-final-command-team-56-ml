"""
FastAPI сервис для ML-рекомендаций дейтинг-сервиса.
"""

import sys
from pathlib import Path
from threading import Lock

# Добавляем src в path для импортов
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Literal
from dataclasses import asdict
import logging

from ml_service import init_ml_service, MLService
from ranking_model import DatingRanker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Dating ML Service API",
    description="Персонализированная система рекомендаций для дейтинг-сервиса",
    version="1.0.0"
)

ml_service: Optional[MLService] = None
ranking_model: Optional[DatingRanker] = None
admin_lock = Lock()


def _build_ranking_model() -> DatingRanker:
    """Создает ranker и по возможности загружает обученный артефакт."""
    model = DatingRanker()
    model.load_data()
    try:
        model.load()
        logger.info("Обученная модель ранжирования загружена")
    except Exception as e:
        logger.warning(f"Не удалось загрузить обученную модель ранжирования: {e}. Используем fallback.")
    return model


def _runtime_status() -> dict:
    """Сводный статус рантайма для health/admin ручек."""
    ml_loaded = ml_service is not None and ml_service.is_loaded
    ranking_loaded = ranking_model is not None and ranking_model.is_loaded
    ranking_trained = ranking_loaded and getattr(ranking_model, "model", None) is not None

    users_count = 0
    clusters_count = 0
    backend_profiles_count = 0
    backend_events_count = 0
    if ml_loaded:
        health = ml_service.health_check()
        users_count = int(health.get("users_count", 0))
        clusters_count = int(health.get("clusters_count", 0))
    if ranking_loaded and getattr(ranking_model, "backend_event_store", None) is not None:
        backend_profiles_count = len(ranking_model.backend_event_store.user_profiles)
        backend_events_count = int(ranking_model.backend_event_store.events_count)

    return {
        "status": "healthy" if ml_loaded else "not_loaded",
        "ml_service_loaded": ml_loaded,
        "ranking_loaded": ranking_loaded,
        "ranking_trained": ranking_trained,
        "users_count": users_count,
        "clusters_count": clusters_count,
        "backend_profiles_count": backend_profiles_count,
        "backend_events_count": backend_events_count,
    }


def _reload_runtime() -> dict:
    """Перезагружает ML service и ranker из артефактов на диске."""
    global ml_service, ranking_model
    ml_service = init_ml_service()
    ranking_model = _build_ranking_model()
    return _runtime_status()


@app.on_event("startup")
async def startup_event():
    """Инициализация ML-сервиса при старте приложения."""
    global ml_service, ranking_model
    logger.info("Инициализация ML-сервиса...")
    ml_service = init_ml_service()
    logger.info(f"ML-сервис загружен: {ml_service.health_check()}")

    logger.info("Инициализация модели ранжирования...")
    ranking_model = _build_ranking_model()


# === Pydantic модели ===

class RecommendationResponse(BaseModel):
    """Модель рекомендации в ответе API."""
    party_rk: str = Field(..., description="ID кандидата")
    cluster: int = Field(..., description="Кластер кандидата")
    similarity: float = Field(..., description="Косинусная схожесть [0, 1]")
    match_score: float = Field(..., description="Итоговый score совместимости [0, 1]")
    explanation: str = Field(..., description="Безопасное объяснение совместимости")
    interpretation_summary: str = Field(..., description="Расширенное human-readable объяснение")
    positive_factors: List[str] = Field(default_factory=list, description="Основные факторы, повышающие score")
    negative_factors: List[str] = Field(default_factory=list, description="Факторы, снижающие score")
    matched_categories: List[str] = Field(default_factory=list, description="Главные совпадающие категории трат")
    matched_time_patterns: List[str] = Field(default_factory=list, description="Совпадающие временные паттерны")
    matched_lifestyle_signals: List[str] = Field(default_factory=list, description="Совпадающие lifestyle-сигналы")
    caution_flags: List[str] = Field(default_factory=list, description="Явные ограничения и риски по паре")
    top_signal_components: List[str] = Field(default_factory=list, description="Главные драйверы ранга")
    confidence_score: float = Field(default=0.0, description="Уверенность модели в качестве мэтча [0, 1]")
    confidence_level: str = Field(default="low", description="Квантованная уверенность: low/medium/high")
    score_breakdown: Dict[str, float] = Field(default_factory=dict, description="Числовой вклад отдельных сигналов")


class RecommendationsResponse(BaseModel):
    """Ответ API с рекомендациями."""
    user_id: str
    cluster: int
    recommendations: List[RecommendationResponse]
    total: int


class RankedIdsResponse(BaseModel):
    """Ответ API для backend с отсортированными ID кандидатов."""
    user_id: str
    cluster: int
    candidate_ids: List[str]
    total: int
    used_ranking: bool


class MatchExplanationResponse(BaseModel):
    """Ответ с объяснением совместимости."""
    user_cluster: int
    candidate_cluster: int
    same_cluster: bool
    match_score: float
    explanation: str
    compatibility_factors: List[str]


class ClusterInfoResponse(BaseModel):
    """Информация о кластере."""
    cluster_id: int
    size: int
    size_pct: str
    avg_transactions: float
    avg_categories: float
    avg_diversity: float


class HealthResponse(BaseModel):
    """Статус здоровья сервиса."""
    status: str
    users_count: int
    clusters_count: int


class ServiceStatusResponse(BaseModel):
    """Расширенный статус сервиса и моделей."""
    status: str
    ml_service_loaded: bool
    ranking_loaded: bool
    ranking_trained: bool
    users_count: int
    clusters_count: int
    backend_profiles_count: int = 0
    backend_events_count: int = 0


class BatchRankedIdsRequest(BaseModel):
    """Запрос на батчевую выдачу отсортированных ID."""
    user_ids: List[str] = Field(..., min_length=1, max_length=100)
    limit: int = Field(default=50, ge=1, le=100)
    use_ranking: bool = Field(default=True)


class BatchRankedIdsItem(BaseModel):
    """Результат ранжирования для одного пользователя."""
    user_id: str
    cluster: Optional[int] = None
    candidate_ids: List[str]
    total: int
    used_ranking: bool
    error: Optional[str] = None


class BatchRankedIdsResponse(BaseModel):
    """Ответ для батчевого backend-запроса."""
    results: List[BatchRankedIdsItem]
    total_users: int


class ReloadResponse(BaseModel):
    """Ответ перезагрузки артефактов."""
    status: str
    ml_service_loaded: bool
    ranking_loaded: bool
    ranking_trained: bool
    users_count: int
    clusters_count: int
    backend_profiles_count: int = 0
    backend_events_count: int = 0


class FeedbackRequest(BaseModel):
    """Событие online feedback от backend."""
    user_id: str
    candidate_id: str
    action: Literal["like", "dislike"]


class CategoryPreferenceItem(BaseModel):
    """Вес категории в online preference profile."""
    category: str
    score: float


class FeedbackResponse(BaseModel):
    """Результат записи like/dislike."""
    status: str
    user_id: str
    candidate_id: str
    action: str
    likes_count: int
    dislikes_count: int
    top_liked_categories: List[CategoryPreferenceItem]
    top_disliked_categories: List[CategoryPreferenceItem]


class UserPreferenceResponse(BaseModel):
    """Текущий online preference profile пользователя."""
    user_id: str
    likes_count: int
    dislikes_count: int
    top_liked_categories: List[CategoryPreferenceItem]
    top_disliked_categories: List[CategoryPreferenceItem]
    preference_delta: List[CategoryPreferenceItem]
    updated_at: Optional[str] = None


class RetrainRequest(BaseModel):
    """Параметры переобучения ranker."""
    n_samples: int = Field(default=10000, ge=100, le=100000)
    model_path: str = Field(default="models/ranking_model.joblib")


class RetrainResponse(BaseModel):
    """Результат переобучения ранжирующей модели."""
    status: str
    n_samples: int
    trained_pairs: int
    model_path: str
    ranking_loaded: bool
    ranking_trained: bool


class BackendUserProfile(BaseModel):
    """Профиль пользователя из backend для pair features и фильтрации."""
    user_id: str
    age: Optional[int] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    city: Optional[str] = None
    gender: Optional[str] = None
    preferred_gender: Optional[str] = None
    interests: List[str] = Field(default_factory=list)
    last_active_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BackendProfilesUpsertRequest(BaseModel):
    """Пакет backend-профилей."""
    profiles: List[BackendUserProfile] = Field(..., min_length=1, max_length=5000)


class BackendProfilesUpsertResponse(BaseModel):
    """Результат upsert профилей."""
    status: str
    updated_profiles: int


class BackendEventRequest(BaseModel):
    """Базовое interaction событие из backend."""
    user_id: str
    candidate_id: str
    occurred_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BackendSwipeEventRequest(BackendEventRequest):
    """Swipe-событие like/dislike."""
    action: Literal["like", "dislike"]


class BackendBatchEventItem(BaseModel):
    """Один элемент batch ingestion interaction events."""
    event_type: Literal["impression", "like", "dislike", "match", "chat_start", "reply", "block", "report"]
    user_id: str
    candidate_id: str
    occurred_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BackendBatchEventRequest(BaseModel):
    """Пакет interaction events из backend."""
    events: List[BackendBatchEventItem] = Field(..., min_length=1, max_length=5000)


class BackendEventResponse(BaseModel):
    """Результат записи backend interaction event."""
    status: str
    event_id: int
    event_type: str
    user_id: str
    candidate_id: str
    user_stats: Dict[str, Any]
    pair_stats: Dict[str, Any]
    preference_summary: Optional[Dict[str, Any]] = None


class BackendBatchEventResponse(BaseModel):
    """Результат батчевой загрузки событий."""
    status: str
    processed_events: int
    total_events: int


class BackendUserStatsResponse(BaseModel):
    """Interaction-агрегаты пользователя."""
    stats: Dict[str, Any]


class BackendPairStatsResponse(BaseModel):
    """Interaction-агрегаты пары."""
    stats: Dict[str, Any]


class BackendProfileResponse(BaseModel):
    """Сохраненный backend-профиль пользователя."""
    profile: Dict[str, Any]


def _require_ranking_model() -> DatingRanker:
    """Возвращает загруженный ranker или кидает 503."""
    if ranking_model is None or not ranking_model.is_loaded:
        raise HTTPException(status_code=503, detail="Модель ранжирования не загружена")
    return ranking_model


def _record_backend_event(
    event_type: str,
    user_id: str,
    candidate_id: str,
    occurred_at: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Записывает backend event через ranker/store и приводит ошибки к HTTP."""
    ranker = _require_ranking_model()
    with admin_lock:
        try:
            result = ranker.record_interaction_event(
                event_type=event_type,
                user_id=user_id,
                candidate_id=candidate_id,
                occurred_at=occurred_at,
                metadata=metadata,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.exception("Не удалось записать backend event")
            raise HTTPException(status_code=500, detail=f"Ошибка записи backend event: {e}") from e

    event = result["event"]
    return {
        "status": "recorded",
        "event_id": int(event["event_id"]),
        "event_type": str(event["event_type"]),
        "user_id": str(event["user_id"]),
        "candidate_id": str(event["candidate_id"]),
        "user_stats": result["user_stats"],
        "pair_stats": result["pair_stats"],
        "preference_summary": result.get("preference_summary"),
    }


def _get_ranked_payload(user_id: str, limit: int, use_ranking: bool):
    """Получает рекомендации в едином внутреннем формате."""
    if ml_service is None or not ml_service.is_loaded:
        raise HTTPException(status_code=503, detail="ML-сервис не загружен")

    user_cluster = ml_service.get_user_cluster(user_id)
    if user_cluster is None:
        raise HTTPException(
            status_code=404,
            detail=f"Пользователь {user_id[:20]}... не найден"
        )

    if use_ranking and ranking_model is not None:
        try:
            ranked_recs = ranking_model.get_recommendations_with_ranking(user_id, limit=limit)
            if ranked_recs:
                return user_cluster, ranked_recs, True
        except Exception as e:
            logger.warning(f"Ошибка модели ранжирования: {e}. Используем fallback.")

    fallback_recs = ml_service.get_recommendations(user_id, limit=limit)
    if not fallback_recs:
        raise HTTPException(
            status_code=404,
            detail="Не удалось получить рекомендации для пользователя"
        )

    normalized_recs = [
        {
            'candidate_id': rec.party_rk,
            'cluster': rec.cluster,
            'cosine_similarity': rec.similarity,
            'rank_score': rec.match_score,
            'explanation': rec.explanation,
        }
        for rec in fallback_recs
    ]
    return user_cluster, normalized_recs, False


# === API Endpoints ===

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Проверка здоровья сервиса.
    """
    if ml_service is None or not ml_service.is_loaded:
        raise HTTPException(status_code=503, detail="ML-сервис не загружен")
    
    health = ml_service.health_check()
    return HealthResponse(**health)


@app.get("/status", response_model=ServiceStatusResponse, tags=["Health"])
async def service_status():
    """Расширенный статус рантайма и моделей."""
    return ServiceStatusResponse(**_runtime_status())


@app.get(
    "/recommendations/{user_id}",
    response_model=RecommendationsResponse,
    tags=["Recommendations"],
    summary="Персонализированные рекомендации с ранжированием"
)
async def get_recommendations(
    user_id: str,
    limit: int = Query(default=50, ge=1, le=100, description="Количество рекомендаций (1-100)"),
    use_ranking: bool = Query(default=True, description="Использовать модель ранжирования")
):
    """
    Возвращает отсортированные рекомендации для пользователя.
    
    **user_id** — ID пользователя (party_rk)
    
    **limit** — количество рекомендаций (по умолчанию 50, макс 100)
    
    **use_ranking** — использовать модель ранжирования (True) или базовую логику (False)
    
    Рекомендации возвращаются в порядке убывания match_score.
    
    ---
    
    ## Алгоритм:
    1. **Retrieval**: Поиск кандидатов через Nearest Neighbors по поведенческим признакам
    2. **Ranking**: Модель XGBoost Ranker оценивает релевантность каждой пары
    3. **Post-processing**: Diversity penalty для избежания однообразия
    """
    user_cluster, ranked_recs, _ = _get_ranked_payload(user_id, limit, use_ranking)

    recommendations = []
    for rec in ranked_recs:
        explanation = rec.get('explanation')
        if explanation is None:
            match_info = ml_service.explain_match(user_id, rec['candidate_id'])
            explanation = match_info.explanation if match_info else "Персонализированный подбор"

        recommendations.append(RecommendationResponse(
            party_rk=rec['candidate_id'],
            cluster=rec['cluster'],
            similarity=rec['cosine_similarity'],
            match_score=rec['rank_score'],
            explanation=explanation,
            interpretation_summary=rec.get('interpretation_summary', explanation),
            positive_factors=rec.get('positive_factors', []),
            negative_factors=rec.get('negative_factors', []),
            matched_categories=rec.get('matched_categories', []),
            matched_time_patterns=rec.get('matched_time_patterns', []),
            matched_lifestyle_signals=rec.get('matched_lifestyle_signals', []),
            caution_flags=rec.get('caution_flags', []),
            top_signal_components=rec.get('top_signal_components', []),
            confidence_score=rec.get('confidence_score', 0.0),
            confidence_level=rec.get('confidence_level', 'low'),
            score_breakdown=rec.get('score_breakdown', {}),
        ))

    return RecommendationsResponse(
        user_id=user_id,
        cluster=user_cluster,
        recommendations=recommendations,
        total=len(recommendations)
    )


@app.get(
    "/recommendations/{user_id}/ids",
    response_model=RankedIdsResponse,
    tags=["Recommendations"],
    summary="Отсортированный список candidate_id для backend"
)
async def get_ranked_candidate_ids(
    user_id: str,
    limit: int = Query(default=50, ge=1, le=100, description="Количество кандидатов (1-100)"),
    use_ranking: bool = Query(default=True, description="Использовать модель ранжирования")
):
    """
    Возвращает только отсортированные ID кандидатов для backend-интеграции.
    """
    user_cluster, ranked_recs, used_ranking = _get_ranked_payload(user_id, limit, use_ranking)

    return RankedIdsResponse(
        user_id=user_id,
        cluster=user_cluster,
        candidate_ids=[rec['candidate_id'] for rec in ranked_recs],
        total=len(ranked_recs),
        used_ranking=used_ranking,
    )


@app.post(
    "/recommendations/ids/batch",
    response_model=BatchRankedIdsResponse,
    tags=["Recommendations"],
    summary="Батчевая выдача отсортированных candidate_id"
)
async def get_ranked_candidate_ids_batch(request: BatchRankedIdsRequest):
    """
    Возвращает ранжированные candidate_id сразу для нескольких пользователей.

    Ошибка по одному user_id не валит весь запрос: она возвращается внутри элемента results.
    """
    results: List[BatchRankedIdsItem] = []

    for user_id in request.user_ids:
        try:
            user_cluster, ranked_recs, used_ranking = _get_ranked_payload(
                user_id=user_id,
                limit=request.limit,
                use_ranking=request.use_ranking,
            )
            results.append(BatchRankedIdsItem(
                user_id=user_id,
                cluster=user_cluster,
                candidate_ids=[rec["candidate_id"] for rec in ranked_recs],
                total=len(ranked_recs),
                used_ranking=used_ranking,
            ))
        except HTTPException as exc:
            results.append(BatchRankedIdsItem(
                user_id=user_id,
                cluster=None,
                candidate_ids=[],
                total=0,
                used_ranking=False,
                error=str(exc.detail),
            ))

    return BatchRankedIdsResponse(results=results, total_users=len(results))


@app.get(
    "/match/{user_id}/{candidate_id}",
    response_model=MatchExplanationResponse,
    tags=["Matching"]
)
async def explain_match(
    user_id: str,
    candidate_id: str
):
    """
    Возвращает объяснение совместимости между двумя пользователями.
    """
    if ml_service is None or not ml_service.is_loaded:
        raise HTTPException(status_code=503, detail="ML-сервис не загружен")
    
    explanation = ml_service.explain_match(user_id, candidate_id)
    
    if explanation is None:
        raise HTTPException(
            status_code=404,
            detail="Один или оба пользователя не найдены"
        )
    
    return MatchExplanationResponse(**asdict(explanation))


@app.get(
    "/cluster/{user_id}",
    response_model=dict,
    tags=["Clusters"]
)
async def get_user_cluster(user_id: str):
    """
    Возвращает кластер пользователя.
    """
    if ml_service is None or not ml_service.is_loaded:
        raise HTTPException(status_code=503, detail="ML-сервис не загружен")
    
    cluster = ml_service.get_user_cluster(user_id)
    
    if cluster is None:
        raise HTTPException(
            status_code=404,
            detail=f"Пользователь {user_id[:20]}... не найден"
        )
    
    return {"user_id": user_id, "cluster": cluster}


@app.get(
    "/clusters",
    response_model=List[ClusterInfoResponse],
    tags=["Clusters"]
)
async def get_all_clusters():
    """
    Возвращает информацию обо всех кластерах.
    """
    if ml_service is None or not ml_service.is_loaded:
        raise HTTPException(status_code=503, detail="ML-сервис не загружен")
    
    clusters = ml_service.get_all_clusters()
    return [ClusterInfoResponse(**asdict(c)) for c in clusters]


@app.get(
    "/clusters/{cluster_id}",
    response_model=ClusterInfoResponse,
    tags=["Clusters"]
)
async def get_cluster_info(cluster_id: int):
    """
    Возвращает информацию о конкретном кластере.
    """
    if ml_service is None or not ml_service.is_loaded:
        raise HTTPException(status_code=503, detail="ML-сервис не загружен")
    
    info = ml_service.get_cluster_info(cluster_id)
    
    if info is None:
        raise HTTPException(
            status_code=404,
            detail=f"Кластер {cluster_id} не найден"
        )
    
    return ClusterInfoResponse(**asdict(info))


@app.post(
    "/backend/profiles",
    response_model=BackendProfilesUpsertResponse,
    tags=["Backend"],
    summary="Bulk upsert профилей пользователей из backend"
)
async def upsert_backend_profiles(request: BackendProfilesUpsertRequest):
    """
    Сохраняет backend-профили пользователей для online ranking и последующего retrain.
    """
    ranker = _require_ranking_model()
    with admin_lock:
        try:
            result = ranker.upsert_backend_profiles(
                [profile.model_dump() for profile in request.profiles]
            )
        except Exception as e:
            logger.exception("Не удалось сохранить backend profiles")
            raise HTTPException(status_code=500, detail=f"Ошибка сохранения профилей: {e}") from e

    return BackendProfilesUpsertResponse(
        status="upserted",
        updated_profiles=int(result["updated_profiles"]),
    )


@app.get(
    "/backend/profiles/{user_id}",
    response_model=BackendProfileResponse,
    tags=["Backend"],
    summary="Сохраненный backend-профиль пользователя"
)
async def get_backend_profile(user_id: str):
    """Возвращает backend-профиль пользователя вместе с interaction stats."""
    ranker = _require_ranking_model()
    profile = ranker.backend_event_store.get_profile(user_id)
    return BackendProfileResponse(profile=profile)


@app.get(
    "/backend/stats/{user_id}",
    response_model=BackendUserStatsResponse,
    tags=["Backend"],
    summary="Interaction-статистика пользователя"
)
async def get_backend_user_stats(user_id: str):
    """Возвращает like/dislike/match/chat метрики пользователя из backend history."""
    ranker = _require_ranking_model()
    return BackendUserStatsResponse(stats=ranker.get_backend_user_stats(user_id))


@app.get(
    "/backend/pairs/{user_id}/{candidate_id}",
    response_model=BackendPairStatsResponse,
    tags=["Backend"],
    summary="Interaction-статистика пары пользователей"
)
async def get_backend_pair_stats(user_id: str, candidate_id: str):
    """Возвращает directional + mutual историю конкретной пары."""
    ranker = _require_ranking_model()
    return BackendPairStatsResponse(stats=ranker.get_backend_pair_stats(user_id, candidate_id))


@app.post(
    "/backend/events/impression",
    response_model=BackendEventResponse,
    tags=["Backend"],
    summary="Запись impression event"
)
async def record_impression_event(request: BackendEventRequest):
    """Сохраняет факт показа кандидата пользователю."""
    return BackendEventResponse(
        **_record_backend_event(
            event_type="impression",
            user_id=request.user_id,
            candidate_id=request.candidate_id,
            occurred_at=request.occurred_at,
            metadata=request.metadata,
        )
    )


@app.post(
    "/backend/events/swipe",
    response_model=BackendEventResponse,
    tags=["Backend"],
    summary="Запись swipe like/dislike event"
)
async def record_swipe_event(request: BackendSwipeEventRequest):
    """Сохраняет like/dislike swipe и обновляет online preference profile по категориям."""
    return BackendEventResponse(
        **_record_backend_event(
            event_type=request.action,
            user_id=request.user_id,
            candidate_id=request.candidate_id,
            occurred_at=request.occurred_at,
            metadata=request.metadata,
        )
    )


@app.post(
    "/backend/events/match",
    response_model=BackendEventResponse,
    tags=["Backend"],
    summary="Запись match event"
)
async def record_match_event(request: BackendEventRequest):
    """Сохраняет факт матчa между двумя пользователями."""
    return BackendEventResponse(
        **_record_backend_event(
            event_type="match",
            user_id=request.user_id,
            candidate_id=request.candidate_id,
            occurred_at=request.occurred_at,
            metadata=request.metadata,
        )
    )


@app.post(
    "/backend/events/chat-start",
    response_model=BackendEventResponse,
    tags=["Backend"],
    summary="Запись chat_start event"
)
async def record_chat_start_event(request: BackendEventRequest):
    """Сохраняет факт начала диалога."""
    return BackendEventResponse(
        **_record_backend_event(
            event_type="chat_start",
            user_id=request.user_id,
            candidate_id=request.candidate_id,
            occurred_at=request.occurred_at,
            metadata=request.metadata,
        )
    )


@app.post(
    "/backend/events/reply",
    response_model=BackendEventResponse,
    tags=["Backend"],
    summary="Запись reply event"
)
async def record_reply_event(request: BackendEventRequest):
    """Сохраняет факт ответа в чате."""
    return BackendEventResponse(
        **_record_backend_event(
            event_type="reply",
            user_id=request.user_id,
            candidate_id=request.candidate_id,
            occurred_at=request.occurred_at,
            metadata=request.metadata,
        )
    )


@app.post(
    "/backend/events/block",
    response_model=BackendEventResponse,
    tags=["Backend"],
    summary="Запись block event"
)
async def record_block_event(request: BackendEventRequest):
    """Сохраняет факт блокировки пользователя."""
    return BackendEventResponse(
        **_record_backend_event(
            event_type="block",
            user_id=request.user_id,
            candidate_id=request.candidate_id,
            occurred_at=request.occurred_at,
            metadata=request.metadata,
        )
    )


@app.post(
    "/backend/events/report",
    response_model=BackendEventResponse,
    tags=["Backend"],
    summary="Запись report event"
)
async def record_report_event(request: BackendEventRequest):
    """Сохраняет факт репорта пользователя."""
    return BackendEventResponse(
        **_record_backend_event(
            event_type="report",
            user_id=request.user_id,
            candidate_id=request.candidate_id,
            occurred_at=request.occurred_at,
            metadata=request.metadata,
        )
    )


@app.post(
    "/backend/events/batch",
    response_model=BackendBatchEventResponse,
    tags=["Backend"],
    summary="Batch ingest interaction events из backend"
)
async def record_backend_events_batch(request: BackendBatchEventRequest):
    """Сохраняет пачку interaction events и обновляет online state."""
    _require_ranking_model()
    processed = 0
    with admin_lock:
        try:
            for event in request.events:
                ranking_model.record_interaction_event(
                    event_type=event.event_type,
                    user_id=event.user_id,
                    candidate_id=event.candidate_id,
                    occurred_at=event.occurred_at,
                    metadata=event.metadata,
                )
                processed += 1
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.exception("Не удалось сохранить batch backend events")
            raise HTTPException(status_code=500, detail=f"Ошибка batch ingestion: {e}") from e

    return BackendBatchEventResponse(
        status="recorded",
        processed_events=processed,
        total_events=len(request.events),
    )


@app.post(
    "/feedback/interactions",
    response_model=FeedbackResponse,
    tags=["Feedback"],
    summary="Запись online like/dislike события"
)
async def record_feedback(request: FeedbackRequest):
    """
    Сохраняет like/dislike и немедленно обновляет online preference profile пользователя.

    Следующие рекомендации для этого пользователя начинают учитывать накопленные
    лайкнутые и дизлайкнутые категории других пользователей.
    """
    ranker = _require_ranking_model()
    event_result = _record_backend_event(
        event_type=request.action,
        user_id=request.user_id,
        candidate_id=request.candidate_id,
    )
    summary = event_result.get("preference_summary") or ranker.get_online_preference_summary(request.user_id)

    return FeedbackResponse(
        status="recorded",
        user_id=request.user_id,
        candidate_id=request.candidate_id,
        action=request.action,
        likes_count=summary["likes_count"],
        dislikes_count=summary["dislikes_count"],
        top_liked_categories=[CategoryPreferenceItem(**item) for item in summary["top_liked_categories"]],
        top_disliked_categories=[CategoryPreferenceItem(**item) for item in summary["top_disliked_categories"]],
    )


@app.get(
    "/feedback/{user_id}",
    response_model=UserPreferenceResponse,
    tags=["Feedback"],
    summary="Текущий online preference profile пользователя"
)
async def get_user_preferences(user_id: str):
    """Возвращает накопленные like/dislike предпочтения пользователя по категориям."""
    if ranking_model is None or not ranking_model.is_loaded:
        raise HTTPException(status_code=503, detail="Модель ранжирования не загружена")

    summary = ranking_model.get_online_preference_summary(user_id)
    return UserPreferenceResponse(
        user_id=summary["user_id"],
        likes_count=summary["likes_count"],
        dislikes_count=summary["dislikes_count"],
        top_liked_categories=[CategoryPreferenceItem(**item) for item in summary["top_liked_categories"]],
        top_disliked_categories=[CategoryPreferenceItem(**item) for item in summary["top_disliked_categories"]],
        preference_delta=[CategoryPreferenceItem(**item) for item in summary["preference_delta"]],
        updated_at=summary.get("updated_at"),
    )


@app.post(
    "/admin/models/reload",
    response_model=ReloadResponse,
    tags=["Admin"],
    summary="Перезагрузка моделей и артефактов из файлов"
)
async def reload_models():
    """
    Перечитывает `data/*.csv` и `models/*.joblib` без рестарта процесса.

    Ручка полезна после выкладки новых артефактов на backend/VPS.
    """
    with admin_lock:
        try:
            status = _reload_runtime()
        except Exception as e:
            logger.exception("Не удалось перезагрузить артефакты")
            raise HTTPException(status_code=500, detail=f"Ошибка перезагрузки: {e}") from e

    return ReloadResponse(**status)


@app.post(
    "/admin/ranking/retrain",
    response_model=RetrainResponse,
    tags=["Admin"],
    summary="Переобучение ранжирующей модели"
)
async def retrain_ranking_model(request: RetrainRequest):
    """
    Переобучает ranker на текущих артефактах и hot-reload'ит модель в рантайме.

    Для MVP ручка синхронная. В production ее лучше уводить в background job/queue.
    """
    global ranking_model

    with admin_lock:
        try:
            ranker = DatingRanker()
            ranker.load_data()
            X_train, y_train, qids_train = ranker.generate_training_data(
                n_samples=request.n_samples
            )
            ranker.train(X_train, y_train, qids_train)
            ranker.save(request.model_path)
            ranking_model = ranker
        except Exception as e:
            logger.exception("Ошибка переобучения ranker")
            raise HTTPException(status_code=500, detail=f"Ошибка переобучения: {e}") from e

    return RetrainResponse(
        status="retrained",
        n_samples=request.n_samples,
        trained_pairs=len(X_train),
        model_path=request.model_path,
        ranking_loaded=ranking_model is not None and ranking_model.is_loaded,
        ranking_trained=ranking_model is not None and getattr(ranking_model, "model", None) is not None,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
