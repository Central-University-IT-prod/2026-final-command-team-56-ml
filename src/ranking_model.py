"""
Модель ранжирования пользователей для дейтинг-сервиса.

Использует Learning-to-Rank подход с градиентным бустингом (XGBoost/LightGBM)
для персонализированного ранжирования кандидатов.

Архитектура:
1. Feature Engineering — парные признаки (user, candidate, interaction)
2. Модель ранжирования — XGBoost Ranker / LightGBM LambdaRank
3. Пост-обработка — diversity, freshness, business rules
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from typing import Any, List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import logging
from datetime import datetime, timezone
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from backend_event_store import BackendEventStore
from mlflow_tracking import log_artifacts, log_metrics, log_params, start_mlflow_run

from runtime_limits import (
    DEFAULT_OFFLINE_SAMPLE_SIZE,
    apply_runtime_defaults,
    ensure_float32,
    optimize_dataframe_memory,
    read_cluster_csv_optimized,
    read_feature_csv_optimized,
    resolve_sample_size,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RankingFeatures:
    """Признаки пары пользователей для ранжирования."""
    # ID
    user_id: str
    candidate_id: str
    
    # Кластеры
    user_cluster: int
    candidate_cluster: int
    same_cluster: int  # 0/1
    
    # Активность (разница)
    user_activity: float
    candidate_activity: float
    activity_diff: float
    activity_ratio: float
    
    # Разнообразие категорий
    user_diversity: float
    candidate_diversity: float
    diversity_diff: float
    
    # Социальные паттерны
    user_merchants: float
    candidate_merchants: float
    merchants_diff: float
    
    # MCC разнообразие
    user_mcc_diversity: float
    candidate_mcc_diversity: float
    
    # Временные паттерны
    user_day_ratio: float
    candidate_day_ratio: float
    user_weekend_ratio: float
    candidate_weekend_ratio: float
    
    # Lifestyle группы (доли)
    user_home_family: float
    candidate_home_family: float
    user_entertainment: float
    candidate_entertainment: float
    user_active: float
    candidate_active: float
    user_self_care: float
    candidate_self_care: float
    
    # Cosine similarity по признакам
    cosine_similarity: float
    
    # Евклидово расстояние
    euclidean_distance: float
    
    # Целевая переменная (для обучения)
    relevance_score: Optional[float] = None


class DatingRanker:
    """
    Модель ранжирования для дейтинг-сервиса.
    
    Использует градиентный бустинг с pairwise loss function
    для обучения ранжирования кандидатов.
    """
    
    # Группы lifestyle категорий из features.py
    LIFESTYLE_CATEGORIES = {
        'home_family': ['Супермаркеты', 'Дом/Ремонт', 'Аптеки', 'Медицинские услуги', 'Животные'],
        'entertainment': ['Развлечения', 'Рестораны', 'Фаст Фуд', 'Книги', 'Кино'],
        'active': ['Транспорт', 'Топливо', 'Автоуслуги', 'Аренда авто'],
        'self_care': ['Красота', 'Одежда/Обувь', 'Медицинские услуги'],
        'tech': ['Связь/Телеком', 'Финансовые услуги'],
        'travel': ['Ж/д билеты', 'Авиабилеты', 'Отели', 'Турагентства'],
    }

    CATEGORY_SHARE_COLUMNS = [
        'supermarkets_share',
        'fast_food_share',
        'transport_share',
        'fuel_share',
        'restaurants_share',
        'pharmacies_share',
        'entertainment_share',
    ]

    CATEGORY_LABELS = {
        'supermarkets_share': 'супермаркеты и повседневные покупки',
        'fast_food_share': 'быстрое питание',
        'transport_share': 'транспорт и перемещения',
        'fuel_share': 'автомобильные траты',
        'restaurants_share': 'рестораны и встречи вне дома',
        'pharmacies_share': 'забота о здоровье',
        'entertainment_share': 'развлечения',
    }

    TIME_PATTERN_COLUMNS = [
        'day_activity_ratio',
        'weekend_activity_ratio',
        'evening_activity_ratio',
        'night_activity_ratio',
        'active_day_ratio',
        'peak_hour_share',
    ]

    TIME_SIGNAL_LABELS = {
        'day_activity_ratio': 'дневной ритм',
        'weekend_activity_ratio': 'ритм выходных',
        'evening_activity_ratio': 'вечерняя активность',
        'night_activity_ratio': 'ночная активность',
        'active_day_ratio': 'частота активных дней',
        'peak_hour_share': 'пиковое время активности',
    }

    LIFESTYLE_SHARE_COLUMNS = [
        'lifestyle_home_family',
        'lifestyle_entertainment',
        'lifestyle_active',
        'lifestyle_self_care',
        'lifestyle_tech',
        'lifestyle_travel',
        'lifestyle_sport',
    ]

    LIFESTYLE_SHARE_LABELS = {
        'lifestyle_home_family': 'домашний и семейный паттерн',
        'lifestyle_entertainment': 'досуг и социальная активность',
        'lifestyle_active': 'мобильный образ жизни',
        'lifestyle_self_care': 'забота о себе',
        'lifestyle_tech': 'цифровые сервисы',
        'lifestyle_travel': 'интерес к поездкам',
        'lifestyle_sport': 'спортивные привычки',
    }

    LIFESTYLE_SCORE_COLUMNS = [
        'routine_score',
        'social_score',
        'homebody_score',
        'commuter_score',
        'nightlife_score',
        'exploration_score',
    ]

    LIFESTYLE_SCORE_LABELS = {
        'routine_score': 'уровень рутинности',
        'social_score': 'социальная активность',
        'homebody_score': 'домашний стиль',
        'commuter_score': 'коммьют-паттерн',
        'nightlife_score': 'склонность к вечерней жизни',
        'exploration_score': 'склонность к новизне',
    }

    SCORE_COMPONENT_LABELS = {
        'category_similarity': 'совпадение категорий трат',
        'time_similarity': 'совпадение ритма времени',
        'merchant_similarity': 'похожесть привычных мест',
        'lifestyle_similarity': 'совпадение lifestyle-паттерна',
        'lifestyle_score_similarity': 'согласованность поведенческих скорингов',
        'diversity_profile_similarity': 'сходство по широте интересов',
        'category_overlap': 'пересечение доминирующих категорий',
        'merchant_overlap': 'пересечение привычных сервисов',
        'coarse_similarity': 'базовая похожесть профилей',
        'same_cluster_bonus': 'общий поведенческий сегмент',
        'online_feedback_adjustment': 'учет прошлых лайков и дизлайков',
        'backend_signal_adjustment': 'учет backend-взаимодействий',
        'mutual_interest_bonus': 'взаимный интерес',
        'engagement_alignment': 'ожидаемая вовлеченность',
        'candidate_popularity': 'популярность кандидата',
        'candidate_freshness': 'свежая активность кандидата',
        'history_penalty': 'штраф за негативную историю',
    }
    
    FEATURE_COLUMNS = [
        'same_cluster',
        'activity_diff',
        'activity_ratio',
        'diversity_diff',
        'merchants_diff',
        'user_mcc_diversity',
        'candidate_mcc_diversity',
        'user_day_ratio',
        'candidate_day_ratio',
        'user_weekend_ratio',
        'candidate_weekend_ratio',
        'user_home_family',
        'candidate_home_family',
        'user_entertainment',
        'candidate_entertainment',
        'user_active',
        'candidate_active',
        'user_self_care',
        'candidate_self_care',
        'cosine_similarity',
        'euclidean_distance',
        'category_pattern_similarity',
        'merchant_pattern_similarity',
        'time_pattern_similarity',
        'lifestyle_pattern_similarity',
        'lifestyle_score_similarity',
        'diversity_profile_similarity',
        'category_share_jaccard',
        'merchant_share_jaccard',
        'weekend_diff',
        'evening_diff',
        'night_diff',
        'active_day_ratio_diff',
        'hourly_entropy_diff',
        'peak_hour_diff_norm',
        'routine_diff',
        'social_diff',
        'homebody_diff',
        'commuter_diff',
        'nightlife_diff',
        'exploration_diff',
        'user_like_rate',
        'candidate_like_rate',
        'user_response_rate',
        'candidate_response_rate',
        'candidate_popularity_score',
        'candidate_freshness_score',
        'pair_impression_count',
        'pair_like_count',
        'pair_dislike_count',
        'pair_match_count',
        'pair_chat_start_count',
        'pair_reply_count',
        'candidate_liked_user',
        'mutual_like',
        'blocked_by_any_side',
        'reported_by_any_side',
    ]

    RETRIEVAL_FEATURE_COLUMNS = [
        'transactions',
        'categories',
        'merchants',
        'active_days',
        'mcc_codes',
        'avg_transactions_per_day',
        'category_diversity',
        'active_day_ratio',
        'day_activity_ratio',
        'weekend_activity_ratio',
        'evening_activity_ratio',
        'night_activity_ratio',
        'hourly_entropy',
        'peak_hour_share',
        'lifestyle_home_family',
        'lifestyle_entertainment',
        'lifestyle_active',
        'lifestyle_self_care',
        'routine_score',
        'social_score',
        'homebody_score',
        'commuter_score',
        'nightlife_score',
        'exploration_score',
        'supermarkets_share',
        'fast_food_share',
        'transport_share',
        'fuel_share',
        'restaurants_share',
        'pharmacies_share',
        'entertainment_share',
    ]
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.user_features = None
        self.user_clusters = None
        self.party_to_idx = {}
        self.idx_to_party = {}
        self.nn_model = None
        self.retrieval_feature_columns = []
        self.retrieval_matrix_scaled = None
        self.is_loaded = False
        self.online_feedback_path = Path("data/online_feedback.joblib")
        self.online_feedback = {}
        self.backend_event_store = BackendEventStore()
        self.last_train_metrics: Dict[str, float] = {}

    def _required_user_feature_columns(self, available_columns: Optional[List[str]] = None) -> List[str]:
        """Возвращает минимальный набор колонок user_features для ranker."""
        required_columns = {
            'party_rk',
            'transactions',
            'categories',
            'merchants',
            'active_days',
            'mcc_codes',
            'avg_transactions_per_day',
            'category_diversity',
            'active_day_ratio',
            'day_activity_ratio',
            'weekend_activity_ratio',
            'evening_activity_ratio',
            'night_activity_ratio',
            'hourly_entropy',
            'peak_hour',
            'peak_hour_share',
            'top1_merchant_share',
            'top3_merchant_share',
            *self.CATEGORY_SHARE_COLUMNS,
            *self.TIME_PATTERN_COLUMNS,
            *self.LIFESTYLE_SHARE_COLUMNS,
            *self.LIFESTYLE_SCORE_COLUMNS,
            *self.RETRIEVAL_FEATURE_COLUMNS,
        }

        if available_columns is None:
            return sorted(required_columns)

        dynamic_merchant_columns = [
            col for col in available_columns
            if col.startswith('merchant_') and col.endswith('_share')
        ]
        required_columns.update(dynamic_merchant_columns)
        return [col for col in available_columns if col in required_columns]
        
    def load_data(self, 
                  features_path: str = "data/user_features.csv",
                  clusters_path: str = "data/user_clusters.csv",
                  sample_size: int | None = None):
        """Загружает данные пользователей."""
        apply_runtime_defaults(memory_limit_gb=12, threads=2)
        logger.info("Загрузка данных пользователей...")

        available_columns = list(pd.read_csv(features_path, nrows=0).columns)
        feature_columns = self._required_user_feature_columns(available_columns)
        self.user_features = read_feature_csv_optimized(
            features_path,
            usecols=feature_columns,
            sample_size=sample_size,
        )
        self.user_features = optimize_dataframe_memory(self.user_features)
        self.user_clusters = read_cluster_csv_optimized(clusters_path)
        self.user_clusters = optimize_dataframe_memory(self.user_clusters)
        if sample_size is not None:
            self.user_clusters = self.user_clusters[
                self.user_clusters["party_rk"].isin(self.user_features["party_rk"])
            ].reset_index(drop=True)
        
        # Объединяем
        self.user_features = self.user_features.merge(
            self.user_clusters, on='party_rk', how='left'
        )
        self.user_features = optimize_dataframe_memory(self.user_features)
        
        # Создаем маппинги
        self.party_to_idx = {p: i for i, p in enumerate(self.user_features['party_rk'])}
        self.idx_to_party = {i: p for p, i in self.party_to_idx.items()}
        
        # Строим индекс для быстрого поиска кандидатов
        self._build_index()
        self.load_online_feedback()
        self.backend_event_store.load()
        
        self.is_loaded = True
        logger.info(f"Загружено {len(self.user_features):,} пользователей")
        if sample_size is not None:
            logger.info(f"Используется offline-выборка до {sample_size:,} пользователей")
    
    def _build_index(self):
        """Строит индекс для быстрого поиска кандидатов."""
        logger.info("Построение индекса для ранжирования...")

        dynamic_merchant_columns = [
            col for col in (self.user_features.columns if self.user_features is not None else [])
            if col.startswith('merchant_') and col.endswith('_share')
        ]
        self.retrieval_feature_columns = self._resolve_feature_columns(
            self.RETRIEVAL_FEATURE_COLUMNS + dynamic_merchant_columns
        )
        X = self._get_feature_matrix(self.retrieval_feature_columns)

        # Нормализация
        X_scaled = ensure_float32(self.scaler.fit_transform(X))
        self.retrieval_matrix_scaled = X_scaled
        
        # Nearest Neighbors для initial candidate retrieval
        self.nn_model = NearestNeighbors(
            n_neighbors=100,
            metric='cosine',
            algorithm='brute'
        )
        self.nn_model.fit(X_scaled)

        logger.info("Индекс построен")

    def _resolve_neighbor_count(self, requested_neighbors: int) -> int:
        """Ограничивает число соседей реальным числом пользователей."""
        total_users = len(self.user_features) if self.user_features is not None else 0
        if total_users <= 1:
            return 1
        return min(max(requested_neighbors, 1), total_users)

    def _build_score_breakdown(self, row: pd.Series) -> Dict[str, float]:
        """Собирает интерпретируемый breakdown эвристического compatibility score."""
        return {
            'category_similarity': 0.30 * float(row.get('category_pattern_similarity', 0.0)),
            'time_similarity': 0.25 * float(row.get('time_pattern_similarity', 0.0)),
            'merchant_similarity': 0.20 * float(row.get('merchant_pattern_similarity', 0.0)),
            'lifestyle_similarity': 0.15 * float(row.get('lifestyle_pattern_similarity', 0.0)),
            'lifestyle_score_similarity': 0.10 * float(row.get('lifestyle_score_similarity', 0.0)),
            'diversity_profile_similarity': 0.10 * float(row.get('diversity_profile_similarity', 0.0)),
            'category_overlap': 0.05 * float(row.get('category_share_jaccard', 0.0)),
            'merchant_overlap': 0.05 * float(row.get('merchant_share_jaccard', 0.0)),
            'coarse_similarity': 0.05 * float(row.get('cosine_similarity', 0.0)),
            'same_cluster_bonus': 0.05 * float(row.get('same_cluster', 0.0)),
            'online_feedback_adjustment': float(row.get('online_feedback_adjustment', 0.0)),
            'backend_signal_adjustment': float(row.get('backend_signal_adjustment', 0.0)),
            'mutual_interest_bonus': float(row.get('mutual_interest_bonus', 0.0)),
            'engagement_alignment': float(row.get('engagement_alignment', 0.0)),
            'candidate_popularity': 0.03 * float(row.get('candidate_popularity_score', 0.0)),
            'candidate_freshness': 0.02 * float(row.get('candidate_freshness_score', 0.0)),
            'history_penalty': -float(row.get('history_penalty', 0.0)),
        }

    def _top_signal_components(self, breakdown: Dict[str, float], limit: int = 4) -> List[str]:
        """Возвращает главные положительные драйверы ранга в человекочитаемом виде."""
        top_components = sorted(
            (
                (component, float(value))
                for component, value in breakdown.items()
                if float(value) > 0
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:limit]
        return [
            self.SCORE_COMPONENT_LABELS.get(component, component)
            for component, _ in top_components
        ]

    def _top_overlap_labels(
        self,
        user: pd.Series,
        candidate: pd.Series,
        columns: List[str],
        labels: Dict[str, str],
        threshold: float = 0.08,
        limit: int = 3,
    ) -> List[str]:
        """Возвращает доминирующие пересечения по долям."""
        overlaps = []
        for column in columns:
            overlap = min(
                self._safe_float(user.get(column, 0.0)),
                self._safe_float(candidate.get(column, 0.0)),
            )
            if overlap >= threshold:
                overlaps.append((labels.get(column, column), overlap))

        overlaps.sort(key=lambda item: item[1], reverse=True)
        return [label for label, _ in overlaps[:limit]]

    def _build_matched_categories(self, user: pd.Series, candidate: pd.Series) -> List[str]:
        """Возвращает основные совпадающие категории трат."""
        return self._top_overlap_labels(
            user,
            candidate,
            self.CATEGORY_SHARE_COLUMNS,
            self.CATEGORY_LABELS,
            threshold=0.06,
            limit=3,
        )

    def _build_matched_time_patterns(self, row: pd.Series) -> List[str]:
        """Возвращает совпадающие временные паттерны."""
        patterns = []
        if float(row.get('time_pattern_similarity', 0.0)) >= 0.75:
            patterns.append("общий ритм дня")
        if float(row.get('weekend_diff', 1.0)) <= 0.10:
            patterns.append("похожая структура выходных")
        if float(row.get('evening_diff', 1.0)) <= 0.10:
            patterns.append("схожая вечерняя активность")
        if float(row.get('night_diff', 1.0)) <= 0.05:
            patterns.append("сопоставимая ночная активность")
        if float(row.get('active_day_ratio_diff', 1.0)) <= 0.05:
            patterns.append("похожая частота активных дней")
        if float(row.get('peak_hour_diff_norm', 1.0)) <= 0.10:
            patterns.append("схожий пиковый час активности")
        return patterns[:3]

    def _build_matched_lifestyle_signals(self, user: pd.Series, candidate: pd.Series, row: pd.Series) -> List[str]:
        """Возвращает совпадающие lifestyle-паттерны."""
        matched = self._top_overlap_labels(
            user,
            candidate,
            self.LIFESTYLE_SHARE_COLUMNS,
            self.LIFESTYLE_SHARE_LABELS,
            threshold=0.08,
            limit=2,
        )
        for column in self.LIFESTYLE_SCORE_COLUMNS:
            diff_value = float(row.get(column.replace('_score', '_diff'), 1.0))
            mean_level = 0.5 * (
                self._safe_float(user.get(column, 0.0)) + self._safe_float(candidate.get(column, 0.0))
            )
            if diff_value <= 0.10 and mean_level >= 0.20:
                matched.append(self.LIFESTYLE_SCORE_LABELS.get(column, column))
            if len(matched) >= 3:
                break
        return matched[:3]

    def _build_caution_flags(self, row: pd.Series) -> List[str]:
        """Возвращает явные риски и ограничения по паре."""
        flags = []
        if float(row.get('blocked_by_any_side', 0.0)) >= 1.0:
            flags.append("в истории пары есть блокировка")
        if float(row.get('reported_by_any_side', 0.0)) >= 1.0:
            flags.append("в истории пары есть негативный репорт")
        if float(row.get('pair_dislike_count', 0.0)) >= 1.0:
            flags.append("между пользователями уже были дизлайки")
        if float(row.get('category_pattern_similarity', 0.0)) <= 0.25:
            flags.append("слабое совпадение по категориям трат")
        if float(row.get('time_pattern_similarity', 0.0)) <= 0.25:
            flags.append("слабое совпадение по ритму жизни")
        if float(row.get('merchant_pattern_similarity', 0.0)) <= 0.20:
            flags.append("почти нет общих привычных мест")
        if float(row.get('weekend_diff', 0.0)) >= 0.25:
            flags.append("сильно различается поведение в выходные")
        if float(row.get('evening_diff', 0.0)) >= 0.25:
            flags.append("заметно отличается вечерняя активность")
        return flags[:4]

    def _build_confidence_score(self, row: pd.Series) -> float:
        """Оценивает уверенность в качестве мэтча."""
        support = (
            0.25 * float(row.get('category_pattern_similarity', 0.0))
            + 0.20 * float(row.get('time_pattern_similarity', 0.0))
            + 0.15 * float(row.get('lifestyle_pattern_similarity', 0.0))
            + 0.10 * float(row.get('lifestyle_score_similarity', 0.0))
            + 0.10 * float(row.get('candidate_response_rate', 0.0))
            + 0.05 * float(row.get('feedback_confidence', 0.0))
            + 0.05 * float(row.get('mutual_like', 0.0))
            + 0.05 * float(row.get('candidate_freshness_score', 0.0))
        )
        risk = (
            0.20 * float(row.get('history_penalty', 0.0))
            + 0.10 * float(row.get('weekend_diff', 0.0))
            + 0.08 * float(row.get('evening_diff', 0.0))
            + 0.06 * float(row.get('night_diff', 0.0))
            + 0.06 * max(0.0, 1.0 - float(row.get('diversity_profile_similarity', 0.0)))
        )
        return float(np.clip(support - risk + 0.10, 0.0, 1.0))

    def _build_confidence_level(self, confidence_score: float) -> str:
        """Квантованная уверенность модели."""
        if confidence_score >= 0.75:
            return "high"
        if confidence_score >= 0.45:
            return "medium"
        return "low"

    def _build_positive_factors(self, row: pd.Series) -> List[str]:
        """Возвращает ключевые позитивные факторы совместимости."""
        factors = []

        if float(row.get('online_feedback_adjustment', 0.0)) >= 0.08:
            factors.append("категории кандидата совпадают с теми, кого пользователь чаще лайкал")
        if float(row.get('mutual_like', 0.0)) >= 1.0:
            factors.append("между пользователями уже есть взаимный позитивный сигнал")
        elif float(row.get('candidate_liked_user', 0.0)) >= 1.0:
            factors.append("кандидат уже проявлял интерес к пользователю")
        if float(row.get('category_pattern_similarity', 0.0)) >= 0.75:
            factors.append("высокое совпадение по категориям трат")
        if float(row.get('time_pattern_similarity', 0.0)) >= 0.75:
            factors.append("схожий ритм дня и недели")
        if float(row.get('merchant_pattern_similarity', 0.0)) >= 0.60:
            factors.append("похожие привычные сервисы и места")
        if float(row.get('lifestyle_pattern_similarity', 0.0)) >= 0.75:
            factors.append("близкий lifestyle-паттерн")
        if float(row.get('candidate_response_rate', 0.0)) >= 0.40:
            factors.append("кандидат стабильно отвечает на взаимодействия")
        if float(row.get('candidate_freshness_score', 0.0)) >= 0.70:
            factors.append("кандидат недавно был активен в сервисе")
        if float(row.get('same_cluster', 0.0)) >= 1.0:
            factors.append("попадание в один поведенческий сегмент")
        if float(row.get('category_share_jaccard', 0.0)) >= 0.50:
            factors.append("есть пересечение по доминирующим категориям")

        return factors

    def _build_negative_factors(self, row: pd.Series) -> List[str]:
        """Возвращает факторы, которые снижают совместимость."""
        factors = []

        if float(row.get('online_feedback_adjustment', 0.0)) <= -0.05:
            factors.append("категории кандидата ближе к тем, кого пользователь чаще дизлайкал")
        if float(row.get('blocked_by_any_side', 0.0)) >= 1.0:
            factors.append("между пользователями уже есть блокировка")
        if float(row.get('reported_by_any_side', 0.0)) >= 1.0:
            factors.append("между пользователями уже есть негативный репорт")
        if float(row.get('pair_dislike_count', 0.0)) >= 1.0:
            factors.append("в истории уже были дизлайки по этой паре")
        if float(row.get('weekend_diff', 0.0)) >= 0.25:
            factors.append("заметно отличается ритм выходных")
        if float(row.get('evening_diff', 0.0)) >= 0.25:
            factors.append("разный вечерний паттерн активности")
        if float(row.get('night_diff', 0.0)) >= 0.12:
            factors.append("разная ночная активность")
        if float(row.get('merchant_pattern_similarity', 0.0)) <= 0.20:
            factors.append("мало общих привычных сервисов")
        if float(row.get('diversity_profile_similarity', 0.0)) <= 0.40:
            factors.append("разный уровень разнообразия интересов")

        return factors

    def _build_interpretation_summary(self, row: pd.Series, breakdown: Dict[str, float]) -> str:
        """Собирает более подробное human-readable объяснение."""
        positive_factors = self._build_positive_factors(row)
        negative_factors = self._build_negative_factors(row)
        component_names = ", ".join(self._top_signal_components(breakdown, limit=3))
        confidence_score = self._build_confidence_score(row)
        confidence_level = self._build_confidence_level(confidence_score)
        confidence_phrase = (
            "высокая уверенность" if confidence_level == "high"
            else "средняя уверенность" if confidence_level == "medium"
            else "низкая уверенность"
        )

        if positive_factors and negative_factors:
            return (
                f"Сильные стороны совпадения: {', '.join(positive_factors[:2])}. "
                f"Что снижает score: {', '.join(negative_factors[:2])}. "
                f"Главные драйверы ранга: {component_names}. "
                f"Итоговая {confidence_phrase}."
            )
        if positive_factors:
            return (
                f"Совпадение выглядит сильным: {', '.join(positive_factors[:3])}. "
                f"Главные драйверы ранга: {component_names}. "
                f"Итоговая {confidence_phrase}."
            )
        if negative_factors:
            return (
                f"Совместимость ограничена: {', '.join(negative_factors[:2])}. "
                f"Главные драйверы ранга: {component_names}. "
                f"Итоговая {confidence_phrase}."
            )
        return (
            "Профили совместимы по совокупности интересов и ритма жизни. "
            f"Главные драйверы ранга: {component_names}. Итоговая {confidence_phrase}."
        )

    def _build_match_explanation(self, row: pd.Series) -> str:
        """Генерирует короткое объяснение совместимости на базе strongest signals."""
        positive_factors = self._build_positive_factors(row)
        if not positive_factors:
            return "Профили совместимы по совокупности интересов и ритма жизни"
        return "Совпадение найдено: " + "; ".join(positive_factors[:2])

    def _resolve_feature_columns(self, feature_candidates: List[str]) -> List[str]:
        """Возвращает список колонок, реально доступных в user_features."""
        if self.user_features is None:
            return []
        return [col for col in feature_candidates if col in self.user_features.columns]

    def _get_feature_matrix(self, feature_columns: List[str]) -> np.ndarray:
        """Подготавливает матрицу фичей для retrieval/scoring."""
        if not feature_columns:
            raise ValueError("Не удалось определить колонки признаков для ранжирования")

        features_df = self.user_features.copy()
        missing_cols = [col for col in feature_columns if col not in features_df.columns]
        for col in missing_cols:
            features_df[col] = 0.0

        return ensure_float32(features_df[feature_columns].fillna(0).values)

    def _safe_float(self, value: object, default: float = 0.0) -> float:
        """Конвертирует значение в float с защитой от pd.NA/NaN."""
        if pd.isna(value):
            return default
        return float(value)

    def _build_vector(self, row: pd.Series, columns: List[str]) -> np.ndarray:
        """Собирает числовой вектор из безопасных значений row.get(..., 0)."""
        return np.array([self._safe_float(row.get(col, 0.0), 0.0) for col in columns], dtype=float)

    def _category_vector_from_row(self, row: pd.Series) -> np.ndarray:
        """Возвращает вектор category share для пользователя."""
        return self._build_vector(row, self.CATEGORY_SHARE_COLUMNS)

    def _empty_feedback_profile(self) -> Dict:
        """Создает пустой online preference profile."""
        return {
            'likes': {col: 0.0 for col in self.CATEGORY_SHARE_COLUMNS},
            'dislikes': {col: 0.0 for col in self.CATEGORY_SHARE_COLUMNS},
            'likes_count': 0,
            'dislikes_count': 0,
            'updated_at': None,
        }

    def load_online_feedback(self, path: str = "data/online_feedback.joblib") -> None:
        """Загружает online feedback store, если он уже существует."""
        feedback_path = Path(path)
        self.online_feedback_path = feedback_path
        if feedback_path.exists():
            self.online_feedback = joblib.load(feedback_path)
        else:
            self.online_feedback = {}

    def save_online_feedback(self, path: Optional[str] = None) -> None:
        """Сохраняет online feedback store на диск."""
        target_path = Path(path) if path is not None else self.online_feedback_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.online_feedback, target_path)
        self.online_feedback_path = target_path

    def _get_feedback_profile(self, user_id: str) -> Dict:
        """Возвращает feedback profile пользователя, создавая его при необходимости."""
        if user_id not in self.online_feedback:
            self.online_feedback[user_id] = self._empty_feedback_profile()
        return self.online_feedback[user_id]

    def _sorted_category_weights(self, weights: Dict[str, float], descending: bool = True) -> List[Dict[str, float]]:
        """Преобразует словарь весов категорий в отсортированный список."""
        ordered = sorted(weights.items(), key=lambda item: item[1], reverse=descending)
        return [
            {'category': category, 'score': float(score)}
            for category, score in ordered
            if float(score) > 0
        ]

    def get_online_preference_summary(self, user_id: str) -> Dict:
        """Возвращает агрегированное описание online preference profile пользователя."""
        profile = self.online_feedback.get(user_id, self._empty_feedback_profile())
        like_weights = profile.get('likes', {})
        dislike_weights = profile.get('dislikes', {})
        preference_delta = {
            category: float(like_weights.get(category, 0.0)) - float(dislike_weights.get(category, 0.0))
            for category in self.CATEGORY_SHARE_COLUMNS
        }
        return {
            'user_id': user_id,
            'likes_count': int(profile.get('likes_count', 0)),
            'dislikes_count': int(profile.get('dislikes_count', 0)),
            'top_liked_categories': self._sorted_category_weights(like_weights)[:5],
            'top_disliked_categories': self._sorted_category_weights(dislike_weights)[:5],
            'preference_delta': self._sorted_category_weights(preference_delta)[:5],
            'updated_at': profile.get('updated_at'),
        }

    def get_backend_user_stats(self, user_id: str) -> Dict[str, Any]:
        """Возвращает агрегированные interaction-метрики пользователя."""
        return self.backend_event_store.get_user_stats(user_id)

    def get_backend_pair_stats(self, user_id: str, candidate_id: str) -> Dict[str, Any]:
        """Возвращает directional + mutual interaction-метрики пары."""
        return self.backend_event_store.get_pair_stats(user_id, candidate_id)

    def upsert_backend_profiles(self, profiles: List[Dict[str, Any]]) -> Dict[str, int]:
        """Upsert backend-профилей для последующего scoring и retrain."""
        return self.backend_event_store.upsert_profiles(profiles)

    def record_interaction_event(
        self,
        event_type: str,
        user_id: str,
        candidate_id: str,
        occurred_at: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Записывает interaction event и синхронизирует online feedback для like/dislike."""
        record = self.backend_event_store.record_event(
            event_type=event_type,
            user_id=user_id,
            candidate_id=candidate_id,
            occurred_at=occurred_at,
            metadata=metadata,
        )

        preference_summary = None
        if (
            event_type in {"like", "dislike"}
            and user_id in self.party_to_idx
            and candidate_id in self.party_to_idx
        ):
            preference_summary = self.record_feedback(user_id, candidate_id, event_type)

        return {
            "event": record,
            "user_stats": self.get_backend_user_stats(user_id),
            "pair_stats": self.get_backend_pair_stats(user_id, candidate_id),
            "preference_summary": preference_summary,
        }

    def record_feedback(self, user_id: str, candidate_id: str, action: str) -> Dict:
        """Записывает like/dislike и обновляет online preference profile пользователя."""
        if self.user_features is None or user_id not in self.party_to_idx:
            raise ValueError(f"Пользователь {user_id} не найден в ML-данных")
        if candidate_id not in self.party_to_idx:
            raise ValueError(f"Кандидат {candidate_id} не найден в ML-данных")
        if action not in {"like", "dislike"}:
            raise ValueError("Поддерживаются только действия like и dislike")

        profile = self._get_feedback_profile(user_id)
        candidate_row = self.user_features.iloc[self.party_to_idx[candidate_id]]
        category_vector = self._category_vector_from_row(candidate_row)
        target_key = 'likes' if action == 'like' else 'dislikes'
        count_key = 'likes_count' if action == 'like' else 'dislikes_count'

        for category, weight in zip(self.CATEGORY_SHARE_COLUMNS, category_vector):
            profile[target_key][category] = float(profile[target_key].get(category, 0.0) + float(weight))

        profile[count_key] = int(profile.get(count_key, 0) + 1)
        profile['updated_at'] = datetime.now(timezone.utc).isoformat()
        self.online_feedback[user_id] = profile
        self.save_online_feedback()
        return self.get_online_preference_summary(user_id)

    def _compute_online_feedback_adjustment(self, user_id: str, candidate_id: str) -> Dict[str, float]:
        """Считает online preference adjustment по накопленным like/dislike категориям."""
        profile = self.online_feedback.get(user_id)
        if not profile or candidate_id not in self.party_to_idx:
            return {
                'online_feedback_adjustment': 0.0,
                'liked_category_affinity': 0.0,
                'disliked_category_penalty': 0.0,
                'feedback_confidence': 0.0,
            }

        candidate_row = self.user_features.iloc[self.party_to_idx[candidate_id]]
        candidate_vector = self._category_vector_from_row(candidate_row)
        likes = np.array([float(profile['likes'].get(col, 0.0)) for col in self.CATEGORY_SHARE_COLUMNS], dtype=float)
        dislikes = np.array([float(profile['dislikes'].get(col, 0.0)) for col in self.CATEGORY_SHARE_COLUMNS], dtype=float)

        likes_count = int(profile.get('likes_count', 0))
        dislikes_count = int(profile.get('dislikes_count', 0))
        total_feedback = likes_count + dislikes_count
        if total_feedback == 0:
            return {
                'online_feedback_adjustment': 0.0,
                'liked_category_affinity': 0.0,
                'disliked_category_penalty': 0.0,
                'feedback_confidence': 0.0,
            }

        liked_affinity = float(np.dot(candidate_vector, likes) / max(likes.sum(), 1e-6))
        disliked_penalty = float(np.dot(candidate_vector, dislikes) / max(dislikes.sum(), 1e-6))
        confidence = min(total_feedback / 10.0, 1.0)
        adjustment = 0.20 * confidence * (liked_affinity - disliked_penalty)

        return {
            'online_feedback_adjustment': float(adjustment),
            'liked_category_affinity': liked_affinity,
            'disliked_category_penalty': disliked_penalty,
            'feedback_confidence': confidence,
        }

    def _compute_backend_signal_adjustment(self, user_id: str, candidate_id: str) -> Dict[str, float]:
        """Считает online adjustment на базе interaction history из backend."""
        pair_features = self.backend_event_store.get_pair_features(user_id, candidate_id)

        positive = (
            0.12 * float(pair_features.get('mutual_like', 0.0))
            + 0.08 * float(pair_features.get('candidate_liked_user', 0.0))
            + 0.04 * min(float(pair_features.get('pair_match_count', 0.0)), 1.0)
            + 0.03 * min(float(pair_features.get('pair_chat_start_count', 0.0)), 1.0)
            + 0.02 * min(float(pair_features.get('pair_reply_count', 0.0)), 1.0)
        )
        engagement_alignment = (
            0.04 * float(pair_features.get('candidate_response_rate', 0.0))
            + 0.03 * float(pair_features.get('candidate_popularity_score', 0.0))
            + 0.02 * float(pair_features.get('candidate_freshness_score', 0.0))
        )
        history_penalty = (
            0.08 * min(float(pair_features.get('pair_dislike_count', 0.0)), 2.0)
            + 0.25 * float(pair_features.get('blocked_by_any_side', 0.0))
            + 0.30 * float(pair_features.get('reported_by_any_side', 0.0))
        )
        adjustment = positive + engagement_alignment - history_penalty

        return {
            **pair_features,
            'mutual_interest_bonus': float(positive),
            'engagement_alignment': float(engagement_alignment),
            'history_penalty': float(history_penalty),
            'backend_signal_adjustment': float(adjustment),
        }

    def _cosine_similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        """Вычисляет cosine similarity с защитой от нулевых векторов."""
        left_norm = np.linalg.norm(left)
        right_norm = np.linalg.norm(right)
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return float(np.dot(left, right) / (left_norm * right_norm))

    def _share_based_jaccard(self, user: pd.Series, candidate: pd.Series, columns: List[str]) -> float:
        """
        Мягкий Jaccard по значимым долям категорий.

        Используем threshold, чтобы сравнивать именно доминирующие паттерны, а не шум.
        """
        user_set = {col for col in columns if float(user.get(col, 0.0) or 0.0) >= 0.10}
        candidate_set = {col for col in columns if float(candidate.get(col, 0.0) or 0.0) >= 0.10}
        if not user_set and not candidate_set:
            return 1.0
        union = user_set | candidate_set
        if not union:
            return 0.0
        return len(user_set & candidate_set) / len(union)

    def _merchant_share_columns(self) -> List[str]:
        """Возвращает динамический список merchant-share колонок."""
        if self.user_features is None:
            return []
        return [
            col for col in self.user_features.columns
            if col.startswith('merchant_') and col.endswith('_share')
        ]
    
    def compute_pairwise_features(self, 
                                   user_id: str, 
                                   candidate_ids: List[str],
                                   user_features_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Вычисляет парные признаки для ранжирования.
        
        Args:
            user_id: ID целевого пользователя
            candidate_ids: Список ID кандидатов
            user_features_df: DataFrame с признаками (опционально)
        
        Returns:
            DataFrame с признаками для каждой пары
        """
        if user_features_df is None:
            user_features_df = self.user_features
        
        # Получаем признаки пользователя
        if user_id not in self.party_to_idx:
            return pd.DataFrame()
        
        user_idx = self.party_to_idx[user_id]
        user_row = user_features_df.iloc[user_idx]
        
        # Получаем признаки кандидатов
        candidate_rows = []
        for cid in candidate_ids:
            if cid in self.party_to_idx:
                idx = self.party_to_idx[cid]
                candidate_rows.append(user_features_df.iloc[idx])
        
        if not candidate_rows:
            return pd.DataFrame()
        
        candidates_df = pd.DataFrame(candidate_rows)
        
        # Вычисляем парные признаки
        features_list = []
        
        for _, cand in candidates_df.iterrows():
            features = self._compute_single_pair_features(user_row, cand)
            features_list.append(features)
        
        return pd.DataFrame(features_list)
    
    def _compute_single_pair_features(self, user: pd.Series, candidate: pd.Series) -> Dict:
        """Вычисляет признаки для одной пары пользователей."""
        # Базовые признаки
        user_activity = user.get('avg_transactions_per_day', 0)
        cand_activity = candidate.get('avg_transactions_per_day', 0)
        
        user_diversity = user.get('category_diversity', 0)
        cand_diversity = candidate.get('category_diversity', 0)
        
        user_merchants = user.get('merchants', 0)
        cand_merchants = candidate.get('merchants', 0)
        
        # Разницы и отношения
        activity_diff = abs(user_activity - cand_activity)
        activity_ratio = min(user_activity, cand_activity) / max(user_activity, cand_activity, 1e-6)
        
        diversity_diff = abs(user_diversity - cand_diversity)
        merchants_diff = abs(user_merchants - cand_merchants)
        
        # Временные признаки (если есть)
        user_day_ratio = user.get('day_activity_ratio', 0.5)
        cand_day_ratio = candidate.get('day_activity_ratio', 0.5)
        user_weekend_ratio = user.get('weekend_activity_ratio', 0.2)
        cand_weekend_ratio = candidate.get('weekend_activity_ratio', 0.2)
        user_evening_ratio = user.get('evening_activity_ratio', 0.2)
        cand_evening_ratio = candidate.get('evening_activity_ratio', 0.2)
        user_night_ratio = user.get('night_activity_ratio', 0.05)
        cand_night_ratio = candidate.get('night_activity_ratio', 0.05)
        user_active_day_ratio = user.get('active_day_ratio', 0.1)
        cand_active_day_ratio = candidate.get('active_day_ratio', 0.1)
        user_hourly_entropy = user.get('hourly_entropy', 0.0)
        cand_hourly_entropy = candidate.get('hourly_entropy', 0.0)
        user_peak_hour = user.get('peak_hour', 12)
        cand_peak_hour = candidate.get('peak_hour', 12)
        
        # Lifestyle признаки (если есть)
        user_home = user.get('lifestyle_home_family', 0.4)
        cand_home = candidate.get('lifestyle_home_family', 0.4)
        user_ent = user.get('lifestyle_entertainment', 0.2)
        cand_ent = candidate.get('lifestyle_entertainment', 0.2)
        user_act = user.get('lifestyle_active', 0.15)
        cand_act = candidate.get('lifestyle_active', 0.15)
        user_self = user.get('lifestyle_self_care', 0.1)
        cand_self = candidate.get('lifestyle_self_care', 0.1)
        
        # Cosine similarity по базовым признакам
        base_cols = ['transactions', 'categories', 'merchants', 'active_days', 
                     'avg_transactions_per_day', 'category_diversity']
        
        user_vec = self._build_vector(user, base_cols)
        cand_vec = self._build_vector(candidate, base_cols)
        
        user_norm = np.linalg.norm(user_vec)
        cand_norm = np.linalg.norm(cand_vec)
        
        if user_norm > 0 and cand_norm > 0:
            cosine_sim = np.dot(user_vec, cand_vec) / (user_norm * cand_norm)
        else:
            cosine_sim = 0.0
        
        euclidean_dist = np.linalg.norm(user_vec - cand_vec)

        category_pattern_similarity = self._cosine_similarity(
            self._build_vector(user, self.CATEGORY_SHARE_COLUMNS),
            self._build_vector(candidate, self.CATEGORY_SHARE_COLUMNS),
        )
        merchant_columns = self._merchant_share_columns()
        merchant_pattern_similarity = self._cosine_similarity(
            self._build_vector(user, merchant_columns),
            self._build_vector(candidate, merchant_columns),
        )
        time_pattern_similarity = self._cosine_similarity(
            self._build_vector(user, self.TIME_PATTERN_COLUMNS),
            self._build_vector(candidate, self.TIME_PATTERN_COLUMNS),
        )
        lifestyle_pattern_similarity = self._cosine_similarity(
            self._build_vector(user, self.LIFESTYLE_SHARE_COLUMNS),
            self._build_vector(candidate, self.LIFESTYLE_SHARE_COLUMNS),
        )
        lifestyle_score_similarity = self._cosine_similarity(
            self._build_vector(user, self.LIFESTYLE_SCORE_COLUMNS),
            self._build_vector(candidate, self.LIFESTYLE_SCORE_COLUMNS),
        )
        category_share_jaccard = self._share_based_jaccard(
            user,
            candidate,
            self.CATEGORY_SHARE_COLUMNS,
        )
        merchant_share_jaccard = self._share_based_jaccard(
            user,
            candidate,
            merchant_columns,
        )

        merchant_ratio = min(user_merchants, cand_merchants) / max(user_merchants, cand_merchants, 1)
        diversity_profile_similarity = float(np.mean([
            max(0.0, 1 - diversity_diff),
            merchant_ratio,
            max(0.0, 1 - abs(user_hourly_entropy - cand_hourly_entropy)),
            max(0.0, 1 - abs(user_active_day_ratio - cand_active_day_ratio)),
        ]))

        backend_pair_features = self.backend_event_store.get_pair_features(
            str(user['party_rk']),
            str(candidate['party_rk']),
        )
        
        return {
            'user_id': user['party_rk'],
            'candidate_id': candidate['party_rk'],
            'user_cluster': int(user.get('cluster', -1)),
            'candidate_cluster': int(candidate.get('cluster', -1)),
            'same_cluster': int(user.get('cluster', -1) == candidate.get('cluster', -1)),
            'user_activity': user_activity,
            'candidate_activity': cand_activity,
            'activity_diff': activity_diff,
            'activity_ratio': activity_ratio,
            'user_diversity': user_diversity,
            'candidate_diversity': cand_diversity,
            'diversity_diff': diversity_diff,
            'user_merchants': user_merchants,
            'candidate_merchants': cand_merchants,
            'merchants_diff': merchants_diff,
            'user_mcc_diversity': user.get('mcc_codes', 0),
            'candidate_mcc_diversity': candidate.get('mcc_codes', 0),
            'user_day_ratio': user_day_ratio,
            'candidate_day_ratio': cand_day_ratio,
            'user_weekend_ratio': user_weekend_ratio,
            'candidate_weekend_ratio': cand_weekend_ratio,
            'user_home_family': user_home,
            'candidate_home_family': cand_home,
            'user_entertainment': user_ent,
            'candidate_entertainment': cand_ent,
            'user_active': user_act,
            'candidate_active': cand_act,
            'user_self_care': user_self,
            'candidate_self_care': cand_self,
            'cosine_similarity': cosine_sim,
            'euclidean_distance': euclidean_dist,
            'category_pattern_similarity': category_pattern_similarity,
            'merchant_pattern_similarity': merchant_pattern_similarity,
            'time_pattern_similarity': time_pattern_similarity,
            'lifestyle_pattern_similarity': lifestyle_pattern_similarity,
            'lifestyle_score_similarity': lifestyle_score_similarity,
            'diversity_profile_similarity': diversity_profile_similarity,
            'category_share_jaccard': category_share_jaccard,
            'merchant_share_jaccard': merchant_share_jaccard,
            'weekend_diff': abs(user_weekend_ratio - cand_weekend_ratio),
            'evening_diff': abs(user_evening_ratio - cand_evening_ratio),
            'night_diff': abs(user_night_ratio - cand_night_ratio),
            'active_day_ratio_diff': abs(user_active_day_ratio - cand_active_day_ratio),
            'hourly_entropy_diff': abs(user_hourly_entropy - cand_hourly_entropy),
            'peak_hour_diff_norm': abs(user_peak_hour - cand_peak_hour) / 23,
            'routine_diff': abs(user.get('routine_score', 0) - candidate.get('routine_score', 0)),
            'social_diff': abs(user.get('social_score', 0) - candidate.get('social_score', 0)),
            'homebody_diff': abs(user.get('homebody_score', 0) - candidate.get('homebody_score', 0)),
            'commuter_diff': abs(user.get('commuter_score', 0) - candidate.get('commuter_score', 0)),
            'nightlife_diff': abs(user.get('nightlife_score', 0) - candidate.get('nightlife_score', 0)),
            'exploration_diff': abs(user.get('exploration_score', 0) - candidate.get('exploration_score', 0)),
            **backend_pair_features,
        }
    
    def compute_relevance_score(self, user: pd.Series, candidate: pd.Series) -> float:
        """
        Вычисляет синтетический relevance score для обучения.
        
        В реальной системе здесь были бы фидбеки пользователей (лайки, мэтчи).
        Для обучения без размеченных данных используем эвристический score.
        """
        pair_features = self._compute_single_pair_features(user, candidate)
        pair_df = pd.DataFrame([pair_features])
        heuristic = float(self._heuristic_score(pair_df)[0])
        return heuristic * 10.0
    
    def generate_training_data(self, n_samples: int = 10000) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Генерирует тренировочные данные с синтетическими relevance scores.
        
        Returns:
            X: Признаки
            y: Relevance scores
            qids: Query IDs (для ranking loss)
        """
        logger.info(f"Генерация {n_samples} тренировочных пар...")

        backend_examples = self.backend_event_store.get_training_examples(limit=n_samples)
        if backend_examples:
            logger.info("Используем реальные interaction events из backend для обучения ранжирования")
            X_list = []
            y_list = []
            qids = []

            for example in backend_examples:
                user_id = example["user_id"]
                candidate_id = example["candidate_id"]
                if user_id not in self.party_to_idx or candidate_id not in self.party_to_idx:
                    continue

                user_row = self.user_features.iloc[self.party_to_idx[user_id]]
                candidate_row = self.user_features.iloc[self.party_to_idx[candidate_id]]
                features = self._compute_single_pair_features(user_row, candidate_row)

                X_list.append(features)
                y_list.append(float(example["label"]))
                qids.append(user_id)

            if X_list:
                X_df = pd.DataFrame(X_list)
                y = np.array(y_list, dtype=float)
                logger.info(f"Сгенерировано {len(X_df)} пар из backend interaction history")
                return X_df, y, qids

            logger.warning("Backend events есть, но ни одна пара не сопоставилась с ML-корпусом. Используем fallback.")
        
        X_list = []
        y_list = []
        qids = []
        
        if self.retrieval_matrix_scaled is None:
            raise RuntimeError("Retrieval matrix не инициализирована")

        neighbors_per_user = self._resolve_neighbor_count(50)
        effective_candidates_per_user = max(neighbors_per_user - 1, 1)
        sample_user_count = int(np.ceil(n_samples / effective_candidates_per_user))
        sample_user_count = min(sample_user_count, len(self.user_features))

        sampled_indices = self.user_features.sample(
            sample_user_count,
            random_state=42,
        ).index.to_numpy()
        sampled_vectors = self.retrieval_matrix_scaled[sampled_indices]

        distances, indices = self.nn_model.kneighbors(
            sampled_vectors,
            n_neighbors=neighbors_per_user,
        )

        for query_pos, user_idx in enumerate(sampled_indices):
            user_row = self.user_features.iloc[user_idx]
            user_id = str(user_row['party_rk'])

            for neighbor_rank, candidate_idx in enumerate(indices[query_pos]):
                if neighbor_rank == 0:
                    continue

                candidate_id = self.idx_to_party[int(candidate_idx)]
                candidate_row = self.user_features.iloc[int(candidate_idx)]

                features = self._compute_single_pair_features(user_row, candidate_row)
                relevance = self.compute_relevance_score(user_row, candidate_row)

                X_list.append(features)
                y_list.append(relevance)
                qids.append(user_id)

                if len(X_list) >= n_samples:
                    break

            if len(X_list) >= n_samples:
                break
        
        X_df = pd.DataFrame(X_list)
        y = np.array(y_list)
        
        logger.info(f"Сгенерировано {len(X_df)} пар")
        
        return X_df, y, qids
    
    def train(self, X: pd.DataFrame, y: np.ndarray, qids: List[str]) -> object:
        """
        Обучает модель ранжирования.
        
        Используем XGBoost Ranker или градиентный бустинг с pairwise loss.
        """
        logger.info("Обучение модели ранжирования...")
        self.last_train_metrics = {}
        
        try:
            import xgboost as xgb
            
            # Подготовка данных для XGBoost
            dtrain = xgb.DMatrix(
                X[self.FEATURE_COLUMNS].values,
                label=y,
                qid=pd.factorize(qids)[0]
            )
            
            # Параметры для ranking
            params = {
                'objective': 'rank:ndcg',
                'eval_metric': ['ndcg', 'map'],
                'max_depth': 6,
                'eta': 0.1,
                'seed': 42,
                'nthread': 4,
            }
            
            self.model = xgb.train(params, dtrain, num_boost_round=100)
            
            # Оценка качества
            predictions = self.model.predict(dtrain)
            ndcg = self._compute_ndcg(y, predictions, qids)
            self.last_train_metrics = {
                'train_ndcg_at_10': float(ndcg),
                'train_rows': float(len(X)),
                'model_type': 'xgboost',
            }
            logger.info(f"NDCG@10 на обучении: {ndcg:.4f}")
            
        except ImportError:
            logger.warning("XGBoost не установлен, используем fallback на GradientBoosting")
            from sklearn.ensemble import GradientBoostingRegressor
            
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
            self.model.fit(X[self.FEATURE_COLUMNS], y)
            predictions = self.model.predict(X[self.FEATURE_COLUMNS])
            ndcg = self._compute_ndcg(y, predictions, qids)
            self.last_train_metrics = {
                'train_ndcg_at_10': float(ndcg),
                'train_rows': float(len(X)),
                'model_type': 'gradient_boosting',
            }
        
        logger.info("Модель обучена")
        return self.model
    
    def _compute_ndcg(self, y_true: np.ndarray, y_pred: np.ndarray, qids: List[str]) -> float:
        """Вычисляет NDCG для оценки качества ранжирования."""
        from sklearn.metrics import ndcg_score
        
        # Группируем по query
        qid_groups = {}
        for i, qid in enumerate(qids):
            if qid not in qid_groups:
                qid_groups[qid] = {'true': [], 'pred': []}
            qid_groups[qid]['true'].append(y_true[i])
            qid_groups[qid]['pred'].append(y_pred[i])
        
        # Вычисляем NDCG для каждой группы
        ndcg_scores = []
        for qid, scores in qid_groups.items():
            if len(scores['true']) > 1:
                ndcg = ndcg_score([scores['true']], [scores['pred']], k=10)
                ndcg_scores.append(ndcg)
        
        return np.mean(ndcg_scores) if ndcg_scores else 0.0
    
    def rank_candidates(self, 
                        user_id: str, 
                        candidate_ids: List[str],
                        top_k: int = 50) -> List[Dict]:
        """
        Ранжирует кандидатов для пользователя.
        
        Args:
            user_id: ID пользователя
            candidate_ids: Список кандидатов для ранжирования
            top_k: Количество лучших кандидатов
        
        Returns:
            Отсортированный список кандидатов с score
        """
        if not self.is_loaded:
            raise RuntimeError("Модель не загружена")
        
        # Вычисляем признаки для пар
        features_df = self.compute_pairwise_features(user_id, candidate_ids)
        
        if features_df.empty:
            return []
        
        # Предсказываем score
        if hasattr(self.model, 'predict'):
            if 'xgb' in str(type(self.model)):
                import xgboost as xgb
                X_pred = xgb.DMatrix(features_df[self.FEATURE_COLUMNS].values)
                scores = self.model.predict(X_pred)
            else:
                scores = self.model.predict(features_df[self.FEATURE_COLUMNS])
        else:
            # Fallback: эвристический scoring
            scores = self._heuristic_score(features_df)
        
        # Добавляем score и сортируем
        features_df['rank_score'] = scores
        
        # Пост-обработка: diversity penalty
        features_df = self._apply_diversity_penalty(features_df, user_id)
        features_df = self._apply_online_feedback_adjustment(features_df, user_id)
        features_df = self._apply_backend_signal_adjustment(features_df, user_id)
        
        # Сортируем по score
        features_df = features_df.sort_values('rank_score', ascending=False)
        
        # Возвращаем top_k
        results = []
        user_row = self.user_features.iloc[self.party_to_idx[user_id]]
        for _, row in features_df.head(top_k).iterrows():
            score_breakdown = self._build_score_breakdown(row)
            positive_factors = self._build_positive_factors(row)
            negative_factors = self._build_negative_factors(row)
            candidate_row = self.user_features.iloc[self.party_to_idx[row['candidate_id']]]
            confidence_score = self._build_confidence_score(row)
            results.append({
                'candidate_id': row['candidate_id'],
                'rank_score': float(row['rank_score']),
                'cluster': int(row['candidate_cluster']),
                'same_cluster': bool(row['same_cluster']),
                'cosine_similarity': float(row['cosine_similarity']),
                'score_breakdown': score_breakdown,
                'positive_factors': positive_factors,
                'negative_factors': negative_factors,
                'matched_categories': self._build_matched_categories(user_row, candidate_row),
                'matched_time_patterns': self._build_matched_time_patterns(row),
                'matched_lifestyle_signals': self._build_matched_lifestyle_signals(user_row, candidate_row, row),
                'caution_flags': self._build_caution_flags(row),
                'top_signal_components': self._top_signal_components(score_breakdown),
                'confidence_score': confidence_score,
                'confidence_level': self._build_confidence_level(confidence_score),
                'interpretation_summary': self._build_interpretation_summary(row, score_breakdown),
                'explanation': self._build_match_explanation(row),
            })
        
        return results
    
    def _heuristic_score(self, features_df: pd.DataFrame) -> np.ndarray:
        """Эвристический scoring если модель не обучена."""
        category_similarity = features_df['category_pattern_similarity'].to_numpy()
        merchant_similarity = features_df['merchant_pattern_similarity'].to_numpy()
        time_similarity = features_df['time_pattern_similarity'].to_numpy()
        lifestyle_similarity = features_df['lifestyle_pattern_similarity'].to_numpy()
        lifestyle_score_similarity = features_df['lifestyle_score_similarity'].to_numpy()
        diversity_profile_similarity = features_df['diversity_profile_similarity'].to_numpy()
        coarse_similarity = features_df['cosine_similarity'].to_numpy()
        same_cluster = features_df['same_cluster'].to_numpy()
        category_jaccard = features_df['category_share_jaccard'].to_numpy()
        merchant_jaccard = features_df['merchant_share_jaccard'].to_numpy()

        return (
            0.30 * category_similarity
            + 0.25 * time_similarity
            + 0.20 * merchant_similarity
            + 0.15 * lifestyle_similarity
            + 0.10 * lifestyle_score_similarity
            + 0.10 * diversity_profile_similarity
            + 0.05 * category_jaccard
            + 0.05 * merchant_jaccard
            + 0.05 * coarse_similarity
            + 0.05 * same_cluster
        )
    
    def _apply_diversity_penalty(self, 
                                  features_df: pd.DataFrame, 
                                  user_id: str,
                                  diversity_weight: float = 0.1) -> pd.DataFrame:
        """
        Применяет penalty за однообразие в выдаче.
        
        Добавляет diversity score чтобы избежать выдачи кандидатов из одного кластера.
        """
        features_df = features_df.copy()
        features_df['diversity_penalty'] = 0.0
        
        # Penalty за повторение кластеров
        cluster_counts = {}
        for idx, row in features_df.iterrows():
            cluster = row['candidate_cluster']
            cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
            
            if cluster_counts[cluster] > 3:
                features_df.loc[idx, 'diversity_penalty'] = (
                    (cluster_counts[cluster] - 3) * diversity_weight
                )
        
        features_df['rank_score'] = features_df.get('rank_score', 0) - features_df['diversity_penalty']
        
        return features_df

    def _apply_online_feedback_adjustment(self, features_df: pd.DataFrame, user_id: str) -> pd.DataFrame:
        """Добавляет online adjustment на основе лайков/дизлайков по категориям."""
        features_df = features_df.copy()

        adjustments = [
            self._compute_online_feedback_adjustment(user_id, candidate_id)
            for candidate_id in features_df['candidate_id']
        ]
        adjustments_df = pd.DataFrame(adjustments)
        for column in adjustments_df.columns:
            features_df[column] = adjustments_df[column].to_numpy()

        features_df['rank_score'] = (
            features_df.get('rank_score', 0).to_numpy()
            + features_df.get('online_feedback_adjustment', 0).to_numpy()
        )
        return features_df

    def _apply_backend_signal_adjustment(self, features_df: pd.DataFrame, user_id: str) -> pd.DataFrame:
        """Добавляет backend interaction adjustment на базе impressions/likes/matches/chats."""
        features_df = features_df.copy()

        adjustments = [
            self._compute_backend_signal_adjustment(user_id, candidate_id)
            for candidate_id in features_df['candidate_id']
        ]
        adjustments_df = pd.DataFrame(adjustments)
        for column in adjustments_df.columns:
            features_df[column] = adjustments_df[column].to_numpy()

        features_df['rank_score'] = (
            features_df.get('rank_score', 0).to_numpy()
            + features_df.get('backend_signal_adjustment', 0).to_numpy()
        )
        return features_df
    
    def get_recommendations_with_ranking(self,
                                          user_id: str,
                                          limit: int = 50) -> List[Dict]:
        """
        Полный пайплайн рекомендаций с ранжированием.
        
        1. Retrieval: находим кандидатов через nearest neighbors
        2. Ranking: ранжируем кандидатов моделью
        """
        if not self.is_loaded:
            raise RuntimeError("Модель не загружена")
        
        if user_id not in self.party_to_idx:
            return []
        
        user_idx = self.party_to_idx[user_id]
        if self.retrieval_matrix_scaled is None:
            raise RuntimeError("Retrieval matrix не инициализирована")
        
        # Retrieval: находим кандидатов
        user_vector = self.retrieval_matrix_scaled[user_idx:user_idx+1]
        
        distances, indices = self.nn_model.kneighbors(
            user_vector,
            n_neighbors=self._resolve_neighbor_count(min(limit * 3, 150)),
        )
        
        candidate_ids = [
            self.idx_to_party[idx] 
            for i, idx in enumerate(indices[0]) 
            if i > 0  # Пропускаем самого пользователя
        ]
        
        # Ranking: ранжируем кандидатов
        ranked = self.rank_candidates(user_id, candidate_ids, top_k=limit)
        
        return ranked

    def get_ranked_candidate_ids(self, user_id: str, limit: int = 50) -> List[str]:
        """Возвращает только отсортированный список candidate_id для backend."""
        ranked = self.get_recommendations_with_ranking(user_id, limit=limit)
        return [item['candidate_id'] for item in ranked]
    
    def save(self, path: str = "models/ranking_model.joblib"):
        """Сохраняет модель."""
        Path(path).parent.mkdir(exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'party_to_idx': self.party_to_idx,
            'idx_to_party': self.idx_to_party,
            'feature_columns': self.FEATURE_COLUMNS,
            'retrieval_feature_columns': self.retrieval_feature_columns,
        }, path)
        logger.info(f"Модель сохранена в {path}")
    
    def load(self, path: str = "models/ranking_model.joblib"):
        """Загружает модель."""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.party_to_idx = data['party_to_idx']
        self.idx_to_party = data['idx_to_party']
        self.FEATURE_COLUMNS = data.get('feature_columns', self.FEATURE_COLUMNS)
        self.retrieval_feature_columns = data.get(
            'retrieval_feature_columns',
            self.RETRIEVAL_FEATURE_COLUMNS,
        )
        self.retrieval_feature_columns = list(self.retrieval_feature_columns)
        self.is_loaded = True
        logger.info("Модель загружена")


def train_ranking_model(sample_size: int | None = None):
    """Обучает модель ранжирования."""
    apply_runtime_defaults(memory_limit_gb=12, threads=2)

    if sample_size is None:
        sample_size = resolve_sample_size(
            ("ML_RANKING_SAMPLE_SIZE", "ML_OFFLINE_SAMPLE_SIZE"),
            default=DEFAULT_OFFLINE_SAMPLE_SIZE,
        )

    print("="*70)
    print("ОБУЧЕНИЕ МОДЕЛИ РАНЖИРОВАНИЯ")
    print("="*70)
    
    with start_mlflow_run("ranking-train", tags={"stage": "ranking"}) as mlflow_run:
        ranker = DatingRanker()
        ranker.load_data(sample_size=sample_size)

        # Генерация тренировочных данных
        X, y, qids = ranker.generate_training_data(n_samples=50000)

        # Разделение на train/val
        from sklearn.model_selection import train_test_split

        X_train, X_val, y_train, y_val, qids_train, qids_val = train_test_split(
            X, y, qids, test_size=0.2, random_state=42
        )
        X_train = optimize_dataframe_memory(X_train)
        X_val = optimize_dataframe_memory(X_val)
        y_train = ensure_float32(y_train)
        y_val = ensure_float32(y_val)

        log_params(mlflow_run, {
            "sample_size": sample_size,
            "users_count": len(ranker.user_features),
            "retrieval_feature_count": len(ranker.retrieval_feature_columns),
            "pair_feature_count": len(ranker.FEATURE_COLUMNS),
            "train_pairs": len(X_train),
            "val_pairs": len(X_val),
            "backend_events_count": ranker.backend_event_store.events_count,
        })

        # Обучение
        ranker.train(X_train, y_train, qids_train)

        # Валидация
        val_ndcg = None
        if hasattr(ranker.model, 'predict'):
            if 'xgb' in str(type(ranker.model)):
                import xgboost as xgb
                X_val_dmatrix = xgb.DMatrix(
                    X_val[ranker.FEATURE_COLUMNS].values,
                    label=y_val,
                    qid=pd.factorize(qids_val)[0]
                )
                y_pred = ranker.model.predict(X_val_dmatrix)
            else:
                y_pred = ranker.model.predict(X_val[ranker.FEATURE_COLUMNS])

            val_ndcg = ranker._compute_ndcg(y_val, y_pred, qids_val)
            print(f"\nNDCG@10 на валидации: {val_ndcg:.4f}")

        # Сохранение
        ranker.save()

        log_metrics(mlflow_run, {
            **ranker.last_train_metrics,
            "val_ndcg_at_10": val_ndcg,
            "target_mean": float(np.mean(y)) if len(y) else 0.0,
        })
        log_artifacts(mlflow_run, ["models/ranking_model.joblib"])

        return ranker


if __name__ == "__main__":
    ranker = train_ranking_model()
    
    # Тестирование
    print("\n" + "="*70)
    print("ТЕСТИРОВАНИЕ РАНЖИРОВАНИЯ")
    print("="*70)
    
    test_user = ranker.user_features['party_rk'].iloc[0]
    print(f"\nТестовый пользователь: {test_user[:20]}...")
    
    recs = ranker.get_recommendations_with_ranking(test_user, limit=10)
    
    print(f"\nТоп-10 рекомендаций:")
    for i, rec in enumerate(recs, 1):
        print(f"{i}. {rec['candidate_id'][:20]}... "
              f"Score: {rec['rank_score']:.3f} "
              f"Cluster: {rec['cluster']}")
