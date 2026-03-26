"""
ML Service API для дейтинг-сервиса.
Интеграция ML-компонента в систему рекомендаций.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
import logging

from runtime_limits import optimize_dataframe_memory, read_cluster_csv_optimized, read_feature_csv_optimized

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Recommendation:
    """Модель рекомендации."""
    party_rk: str
    cluster: int
    similarity: float
    match_score: float
    explanation: str
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MatchExplanation:
    """Модель объяснения совместимости."""
    user_cluster: int
    candidate_cluster: int
    same_cluster: bool
    match_score: float
    explanation: str
    compatibility_factors: List[str]
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClusterInfo:
    """Модель информации о кластере."""
    cluster_id: int
    size: int
    size_pct: str
    avg_transactions: float
    avg_categories: float
    avg_diversity: float
    
    def to_dict(self) -> dict:
        return asdict(self)


class MLService:
    """
    ML-сервис для рекомендательной системы дейтинг-сервиса.
    
    Контракты API:
    - get_recommendations(user_id, limit) -> List[Recommendation]
    - explain_match(user_id, candidate_id) -> MatchExplanation
    - get_cluster_info(cluster_id) -> ClusterInfo
    - get_user_cluster(user_id) -> int
    """
    
    def __init__(self, models_dir: str = "models", data_dir: str = "data"):
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        self.is_loaded = False
        
        # Компоненты
        self.user_features = None
        self.user_clusters = None
        self.cluster_profiles = None
        self.nn_model = None
        self.feature_scaler = None
        self.feature_cols = None
        self.party_to_idx = {}
        self.idx_to_party = {}

    def _restore_cluster_profiles(self, payload: object) -> Optional[pd.DataFrame]:
        """Восстанавливает cluster_profiles из старого или нового формата артефакта."""
        if payload is None:
            return None
        if isinstance(payload, pd.DataFrame):
            return payload
        if isinstance(payload, dict) and payload.get("format") == "records":
            restored = pd.DataFrame(payload.get("records", []))
            if restored.empty:
                return restored
            if "cluster" in restored.columns:
                restored = restored.set_index("cluster")
            return restored
        return None

    def _rebuild_cluster_profiles(self) -> Optional[pd.DataFrame]:
        """Перестраивает cluster_profiles из user_features + user_clusters."""
        if self.user_features is None or 'cluster' not in self.user_features.columns:
            return None

        enriched = self.user_features.copy()
        if enriched.empty:
            return None

        profiles = enriched.groupby('cluster').agg({
            'party_rk': 'count',
            'transactions': 'mean',
            'categories': 'mean',
            'merchants': 'mean',
            'active_days': 'mean',
            'mcc_codes': 'mean',
            'avg_transactions_per_day': 'mean',
            'category_diversity': 'mean',
        }).rename(columns={
            'party_rk': 'size',
            'transactions': 'transactions_mean',
            'categories': 'categories_mean',
            'merchants': 'merchants_mean',
            'active_days': 'active_days_mean',
            'mcc_codes': 'mcc_codes_mean',
            'avg_transactions_per_day': 'avg_transactions_per_day_mean',
            'category_diversity': 'category_diversity_mean',
        })
        return optimize_dataframe_memory(profiles.reset_index().set_index('cluster'))

    def _required_user_feature_columns(self) -> List[str]:
        """Минимальный набор колонок для serving и fallback explainability."""
        required = {
            'party_rk',
            'transactions',
            'categories',
            'merchants',
            'active_days',
            'mcc_codes',
            'avg_transactions_per_day',
            'category_diversity',
        }
        if self.feature_cols:
            required.update(self.feature_cols)
        return sorted(required)
        
    def load(self) -> bool:
        """
        Загружает все модели и данные.
        
        Returns:
            True если загрузка успешна
        """
        logger.info("Загрузка ML-сервиса...")
        
        try:
            # Сначала загружаем retrieval-артефакт, чтобы понять, какие фичи нужны сервису.
            recommender_path = self.models_dir / "recommender.joblib"
            rec_data = joblib.load(recommender_path)
            self.party_to_idx = rec_data['party_to_idx']
            self.idx_to_party = rec_data['idx_to_party']
            self.nn_model = rec_data['nn_model']
            self.feature_scaler = rec_data['feature_scaler']
            self.feature_cols = rec_data['feature_cols']

            # Загружаем признаки пользователей
            features_path = self.data_dir / "user_features.csv"
            self.user_features = read_feature_csv_optimized(
                features_path,
                usecols=self._required_user_feature_columns(),
            )
            self.user_features = optimize_dataframe_memory(self.user_features)
            
            # Загружаем кластеры
            clusters_path = self.data_dir / "user_clusters.csv"
            self.user_clusters = read_cluster_csv_optimized(clusters_path)
            self.user_clusters = optimize_dataframe_memory(self.user_clusters)
            
            # Объединяем
            self.user_features = self.user_features.merge(
                self.user_clusters, on='party_rk', how='left'
            )
            self.user_features = optimize_dataframe_memory(self.user_features)
            
            # Загружаем модель кластеризации
            cluster_model_path = self.models_dir / "cluster_model.joblib"
            try:
                cluster_data = joblib.load(cluster_model_path)
                self.cluster_profiles = self._restore_cluster_profiles(
                    cluster_data.get('cluster_profiles') if isinstance(cluster_data, dict) else None
                )
            except Exception as e:
                logger.warning(
                    "Не удалось загрузить cluster_model.joblib (%s). Перестраиваем cluster_profiles из user_features.",
                    e,
                )
                self.cluster_profiles = None

            if self.cluster_profiles is None:
                self.cluster_profiles = self._rebuild_cluster_profiles()
            
            self.is_loaded = True
            logger.info(f"Загружено {len(self.user_features):,} пользователей")
            return True
            
        except Exception as e:
            logger.error(f"Ошибка загрузки: {e}")
            return False
    
    def get_recommendations(
        self, 
        user_id: str, 
        limit: int = 10
    ) -> List[Recommendation]:
        """
        Получает рекомендации для пользователя.
        
        Args:
            user_id: ID пользователя (party_rk)
            limit: Количество рекомендаций
            
        Returns:
            Список рекомендаций
        """
        if not self.is_loaded:
            raise RuntimeError("ML-сервис не загружен")
        
        if user_id not in self.party_to_idx:
            logger.warning(f"Пользователь {user_id[:20]}... не найден")
            return []
        
        user_idx = self.party_to_idx[user_id]
        user_row = self.user_features.iloc[user_idx]
        user_cluster = user_row.get('cluster', -1)
        
        # Получаем вектор пользователя
        X_user = self.user_features[self.feature_cols].fillna(0).values
        X_user_scaled = self.feature_scaler.transform(X_user)
        user_vector = X_user_scaled[user_idx:user_idx+1]
        
        # Поиск ближайших соседей
        distances, indices = self.nn_model.kneighbors(
            user_vector, n_neighbors=limit + 1
        )
        
        recommendations = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if i == 0:  # Пропускаем самого пользователя
                continue
            
            candidate_party = self.idx_to_party[idx]
            candidate_row = self.user_features.iloc[idx]
            
            # Генерируем объяснение
            explanation = self._generate_explanation(user_row, candidate_row)
            match_score = self._calculate_match_score(user_row, candidate_row)
            
            recommendations.append(Recommendation(
                party_rk=candidate_party,
                cluster=int(candidate_row.get('cluster', -1)),
                similarity=float(1 - dist),
                match_score=match_score,
                explanation=explanation,
            ))
        
        # Сортируем по score
        recommendations.sort(key=lambda x: x.match_score, reverse=True)
        
        return recommendations[:limit]

    def get_recommendation_ids(self, user_id: str, limit: int = 10) -> List[str]:
        """Возвращает только отсортированный список ID кандидатов."""
        recommendations = self.get_recommendations(user_id, limit=limit)
        return [rec.party_rk for rec in recommendations]
    
    def explain_match(
        self, 
        user_id: str, 
        candidate_id: str
    ) -> Optional[MatchExplanation]:
        """
        Возвращает объяснение совместимости между пользователями.
        
        Args:
            user_id: ID первого пользователя
            candidate_id: ID второго пользователя
            
        Returns:
            Объяснение совместимости или None
        """
        if not self.is_loaded:
            raise RuntimeError("ML-сервис не загружен")
        
        if user_id not in self.party_to_idx:
            return None
        if candidate_id not in self.party_to_idx:
            return None
        
        user = self.user_features[self.user_features['party_rk'] == user_id].iloc[0]
        candidate = self.user_features[self.user_features['party_rk'] == candidate_id].iloc[0]
        
        user_cluster = int(user.get('cluster', -1))
        candidate_cluster = int(candidate.get('cluster', -1))
        
        explanation_text = self._generate_explanation(user, candidate)
        match_score = self._calculate_match_score(user, candidate)
        factors = self._get_compatibility_factors(user, candidate)
        
        return MatchExplanation(
            user_cluster=user_cluster,
            candidate_cluster=candidate_cluster,
            same_cluster=user_cluster == candidate_cluster,
            match_score=match_score,
            explanation=explanation_text,
            compatibility_factors=factors,
        )
    
    def get_cluster_info(self, cluster_id: int) -> Optional[ClusterInfo]:
        """
        Возвращает информацию о кластере.
        
        Args:
            cluster_id: ID кластера
            
        Returns:
            Информация о кластере или None
        """
        if not self.is_loaded:
            raise RuntimeError("ML-сервис не загружен")
        
        if self.cluster_profiles is None:
            return None
        
        if cluster_id not in self.cluster_profiles.index:
            return None
        
        profile = self.cluster_profiles.loc[cluster_id]
        total_size = self.cluster_profiles['size'].sum()
        
        return ClusterInfo(
            cluster_id=cluster_id,
            size=int(profile['size']),
            size_pct=f"{profile['size'] / total_size * 100:.1f}%",
            avg_transactions=float(profile.get('transactions_mean', 0)),
            avg_categories=float(profile.get('categories_mean', 0)),
            avg_diversity=float(profile.get('category_diversity_mean', 0)),
        )
    
    def get_user_cluster(self, user_id: str) -> Optional[int]:
        """
        Возвращает кластер пользователя.
        
        Args:
            user_id: ID пользователя
            
        Returns:
            ID кластера или None
        """
        if not self.is_loaded:
            raise RuntimeError("ML-сервис не загружен")
        
        if user_id not in self.party_to_idx:
            return None
        
        user_idx = self.party_to_idx[user_id]
        user_row = self.user_features.iloc[user_idx]
        return int(user_row.get('cluster', -1))
    
    def get_all_clusters(self) -> List[ClusterInfo]:
        """Возвращает информацию обо всех кластерах."""
        if not self.is_loaded:
            return []
        
        clusters = []
        for cluster_id in range(8):  # 8 кластеров
            info = self.get_cluster_info(cluster_id)
            if info:
                clusters.append(info)
        
        return clusters
    
    def _generate_explanation(self, user: pd.Series, candidate: pd.Series) -> str:
        """Генерирует безопасное объяснение совместимости."""
        explanations = []
        
        if user.get('cluster') == candidate.get('cluster'):
            explanations.append("У вас похожий образ жизни")
        
        user_activity = user.get('avg_transactions_per_day', 0)
        cand_activity = candidate.get('avg_transactions_per_day', 0)
        if abs(user_activity - cand_activity) < 1:
            explanations.append("Схожий уровень активности")
        
        user_div = user.get('category_diversity', 0)
        cand_div = candidate.get('category_diversity', 0)
        if abs(user_div - cand_div) < 0.1:
            explanations.append("Похожий круг интересов")
        
        if not explanations:
            explanations.append("Ваши профили дополняют друг друга")
        
        return "; ".join(explanations[:2])
    
    def _calculate_match_score(self, user: pd.Series, candidate: pd.Series) -> float:
        """Рассчитывает общую совместимость."""
        score = 0.5
        
        if user.get('cluster') == candidate.get('cluster'):
            score += 0.2
        
        user_activity = user.get('avg_transactions_per_day', 0)
        cand_activity = candidate.get('avg_transactions_per_day', 0)
        activity_diff = abs(user_activity - cand_activity)
        if activity_diff < 0.5:
            score += 0.15
        elif activity_diff < 1:
            score += 0.05
        
        user_div = user.get('category_diversity', 0)
        cand_div = candidate.get('category_diversity', 0)
        div_diff = abs(user_div - cand_div)
        if div_diff < 0.1:
            score += 0.15
        elif div_diff < 0.2:
            score += 0.05
        
        return min(score, 1.0)
    
    def _get_compatibility_factors(self, user: pd.Series, candidate: pd.Series) -> List[str]:
        """Возвращает факторы совместимости."""
        factors = []
        
        if user.get('cluster') == candidate.get('cluster'):
            factors.append("Похожий образ жизни")
        
        user_act = user.get('avg_transactions_per_day', 0)
        cand_act = candidate.get('avg_transactions_per_day', 0)
        if abs(user_act - cand_act) < 0.5:
            factors.append("Схожий уровень активности")
        
        user_div = user.get('category_diversity', 0)
        cand_div = candidate.get('category_diversity', 0)
        if abs(user_div - cand_div) < 0.1:
            factors.append("Похожий круг интересов")
        
        if not factors:
            factors.append("Дополняющие профили")
        
        return factors
    
    def health_check(self) -> Dict:
        """Проверка здоровья сервиса."""
        return {
            'status': 'healthy' if self.is_loaded else 'not_loaded',
            'users_count': len(self.user_features) if self.is_loaded else 0,
            'clusters_count': 8,
        }


# Глобальный экземпляр сервиса
_ml_service: Optional[MLService] = None


def get_ml_service() -> MLService:
    """Получает или создает ML-сервис."""
    global _ml_service
    if _ml_service is None:
        _ml_service = MLService()
        _ml_service.load()
    return _ml_service


def init_ml_service() -> MLService:
    """Инициализирует ML-сервис."""
    global _ml_service
    _ml_service = MLService()
    _ml_service.load()
    return _ml_service


if __name__ == "__main__":
    # Демо использования
    print("="*70)
    print("ML SERVICE API - ДЕМО")
    print("="*70)
    
    service = init_ml_service()
    
    # Health check
    print(f"\nHealth check: {service.health_check()}")
    
    # Все кластеры
    print("\nКластеры:")
    for cluster in service.get_all_clusters():
        print(f"  {cluster.to_dict()}")
    
    # Тестовый пользователь
    test_user = service.user_features['party_rk'].iloc[0]
    print(f"\nТестовый пользователь: {test_user[:20]}...")
    
    # Рекомендации
    recs = service.get_recommendations(test_user, limit=3)
    print(f"\nРекомендации:")
    for rec in recs:
        print(f"  {rec.to_dict()}")
    
    # Объяснение матча
    if recs:
        candidate = recs[0].party_rk
        explanation = service.explain_match(test_user, candidate)
        print(f"\nОбъяснение матча:")
        print(f"  {explanation.to_dict()}")
