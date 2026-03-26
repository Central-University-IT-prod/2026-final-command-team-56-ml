"""
Система рекомендаций для дейтинг-сервиса.
Использует кластеризацию и поведенческие признаки для подбора совместимых пользователей.
Генерирует безопасные объяснения совместимости без утечки чувствительных данных.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from typing import List, Dict, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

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


class DatingRecommender:
    """Система рекомендаций для дейтинг-сервиса."""
    
    # Шаблоны объяснений совместимости (безопасные, без деталей транзакций)
    EXPLANATION_TEMPLATES = {
        'lifestyle_match': "У вас похожий образ жизни и ритм активности",
        'activity_level': "Вы оба предпочитаете активный образ жизни",
        'diversity_match': "У вас разнообразный круг интересов",
        'cluster_match': "Вы принадлежите к одной социальной группе",
        'complementary': "Ваши интересы дополняют друг друга",
    }
    
    # Категории для объяснений (группировка)
    CATEGORY_GROUPS = {
        'активный отдых': ['Транспорт', 'Топливо', 'Автоуслуги', 'Аренда авто', 'Спорттовары'],
        'дом и семья': ['Супермаркеты', 'Дом/Ремонт', 'Аптеки', 'Животные'],
        'развлечения': ['Развлечения', 'Рестораны', 'Фаст Фуд', 'Кино'],
        'забота о себе': ['Красота', 'Одежда/Обувь', 'Медицинские услуги'],
        'путешествия': ['Ж/д билеты', 'Авиабилеты', 'Отели', 'Турагентства'],
        'технологии': ['Связь/Телеком', 'Финансовые услуги'],
    }
    
    def __init__(self):
        self.user_features = None
        self.user_clusters = None
        self.cluster_model = None
        self.nn_model = None
        self.party_to_idx = {}
        self.idx_to_party = {}

    def _extract_cluster_profiles(self):
        """Нормализует cluster_profiles из dict payload или DataFrame."""
        if isinstance(self.cluster_model, dict):
            payload = self.cluster_model.get('cluster_profiles')
            if isinstance(payload, pd.DataFrame):
                return payload
            if isinstance(payload, dict) and payload.get("format") == "records":
                restored = pd.DataFrame(payload.get("records", []))
                if "cluster" in restored.columns:
                    restored = restored.set_index("cluster")
                return restored
            return None
        return getattr(self.cluster_model, 'cluster_profiles', None)

    def _required_user_feature_columns(self) -> List[str]:
        """Минимальный набор колонок для recommender и explainability."""
        return [
            'party_rk',
            'transactions',
            'categories',
            'merchants',
            'active_days',
            'mcc_codes',
            'avg_transactions_per_day',
            'category_diversity',
        ]
        
    def load_data(self, 
                  features_path: str = "data/user_features.csv",
                  clusters_path: str = "data/user_clusters.csv",
                  model_path: str = "models/cluster_model.joblib",
                  sample_size: int | None = None):
        """Загружает данные и модели."""
        apply_runtime_defaults(memory_limit_gb=12, threads=2)
        print("Загрузка данных...")
        
        # Признаки пользователей
        self.user_features = read_feature_csv_optimized(
            features_path,
            usecols=self._required_user_feature_columns(),
            sample_size=sample_size,
        )
        self.user_features = optimize_dataframe_memory(self.user_features)
        
        # Кластеры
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
        
        # Модель кластеризации
        self.cluster_model = joblib.load(model_path)
        
        # Создаем маппинги
        self.party_to_idx = {
            p: i for i, p in enumerate(self.user_features['party_rk'])
        }
        self.idx_to_party = {
            i: p for p, i in self.party_to_idx.items()
        }
        
        # Строим индекс для поиска соседей
        self._build_index()
        
        print(f"Загружено {len(self.user_features):,} пользователей")
        if sample_size is not None:
            print(f"Используется offline-выборка до {sample_size:,} пользователей")
    
    def _build_index(self):
        """Строит индекс для быстрого поиска кандидатов."""
        print("Построение индекса рекомендаций...")
        
        # Признаки для similarity
        feature_cols = ['transactions', 'categories', 'merchants', 'active_days',
                        'mcc_codes', 'avg_transactions_per_day', 'category_diversity']
        
        X = ensure_float32(self.user_features[feature_cols].fillna(0).values)
        
        # Нормализация
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = ensure_float32(scaler.fit_transform(X))
        
        # Nearest Neighbors для быстрого поиска
        self.nn_model = NearestNeighbors(n_neighbors=50, metric='cosine', algorithm='brute')
        self.nn_model.fit(X_scaled)
        
        # Сохраняем scaler
        self.feature_scaler = scaler
        self.feature_cols = feature_cols
    
    def get_recommendations(self, 
                            user_party_rk: str, 
                            n_recommendations: int = 10,
                            exclude_clusters: bool = False) -> List[Dict]:
        """
        Получает рекомендации для пользователя.
        
        Args:
            user_party_rk: ID пользователя
            n_recommendations: Количество рекомендаций
            exclude_clusters: Исключать ли пользователей из того же кластера
            
        Returns:
            Список рекомендаций с объяснениями
        """
        if user_party_rk not in self.party_to_idx:
            return []
        
        user_idx = self.party_to_idx[user_party_rk]
        user_row = self.user_features.iloc[user_idx]
        user_cluster = user_row.get('cluster', None)
        
        # Находим похожих пользователей
        X_user = self.user_features[self.feature_cols].fillna(0).values
        X_user_scaled = self.feature_scaler.transform(X_user)
        
        user_vector = X_user_scaled[user_idx:user_idx+1]
        
        # Поиск ближайших соседей
        distances, indices = self.nn_model.kneighbors(user_vector, n_neighbors=n_recommendations + 1)
        
        recommendations = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if i == 0:  # Пропускаем самого пользователя
                continue
            
            candidate_party = self.idx_to_party[idx]
            candidate_row = self.user_features.iloc[idx]
            
            # Генерируем объяснение
            explanation = self._generate_explanation(user_row, candidate_row)
            
            recommendations.append({
                'party_rk': candidate_party,
                'cluster': int(candidate_row.get('cluster', -1)),
                'similarity': float(1 - dist),
                'explanation': explanation,
                'match_score': self._calculate_match_score(user_row, candidate_row),
            })
        
        # Сортируем по score
        recommendations.sort(key=lambda x: x['match_score'], reverse=True)
        
        return recommendations[:n_recommendations]
    
    def _generate_explanation(self, user: pd.Series, candidate: pd.Series) -> str:
        """
        Генерирует безопасное объяснение совместимости.
        Не раскрывает конкретные транзакции или чувствительные данные.
        """
        explanations = []
        
        # Проверка кластера
        if user.get('cluster') == candidate.get('cluster'):
            explanations.append(self.EXPLANATION_TEMPLATES['cluster_match'])
        
        # Проверка уровня активности
        user_activity = user.get('avg_transactions_per_day', 0)
        cand_activity = candidate.get('avg_transactions_per_day', 0)
        if abs(user_activity - cand_activity) < 1:
            explanations.append(self.EXPLANATION_TEMPLATES['activity_level'])
        
        # Проверка разнообразия
        user_div = user.get('category_diversity', 0)
        cand_div = candidate.get('category_diversity', 0)
        if abs(user_div - cand_div) < 0.1:
            explanations.append(self.EXPLANATION_TEMPLATES['diversity_match'])
        
        # Если нет специфических совпадений
        if not explanations:
            explanations.append(self.EXPLANATION_TEMPLATES['complementary'])
        
        # Возвращаем 1-2 объяснения
        return "; ".join(explanations[:2])
    
    def _calculate_match_score(self, user: pd.Series, candidate: pd.Series) -> float:
        """
        Рассчитывает общую совместимость.
        Учитывает кластер, активность и разнообразие.
        """
        score = 0.5  # Базовый score
        
        # Бонус за тот же кластер
        if user.get('cluster') == candidate.get('cluster'):
            score += 0.2
        
        # Бонус за похожую активность
        user_activity = user.get('avg_transactions_per_day', 0)
        cand_activity = candidate.get('avg_transactions_per_day', 0)
        activity_diff = abs(user_activity - cand_activity)
        if activity_diff < 0.5:
            score += 0.15
        elif activity_diff < 1:
            score += 0.05
        
        # Бонус за похожее разнообразие
        user_div = user.get('category_diversity', 0)
        cand_div = candidate.get('category_diversity', 0)
        div_diff = abs(user_div - cand_div)
        if div_diff < 0.1:
            score += 0.15
        elif div_diff < 0.2:
            score += 0.05
        
        return min(score, 1.0)
    
    def get_cluster_info(self, cluster_id: int) -> Dict:
        """Возвращает информацию о кластере."""
        profiles = self._extract_cluster_profiles()

        if profiles is None or cluster_id not in profiles.index:
            return {}
        
        profile = profiles.loc[cluster_id]
        return {
            'cluster_id': cluster_id,
            'size': int(profile['size']),
            'size_pct': f"{profile['size'] / profiles['size'].sum() * 100:.1f}%",
            'avg_transactions': profile.get('transactions_mean', 0),
            'avg_categories': profile.get('categories_mean', 0),
            'avg_diversity': profile.get('category_diversity_mean', 0),
        }
    
    def explain_match(self, user_party_rk: str, candidate_party_rk: str) -> Dict:
        """
        Возвращает подробное объяснение совместимости.
        Безопасное - без раскрытия конкретных транзакций.
        """
        if user_party_rk not in self.party_to_idx:
            return {'error': 'User not found'}
        if candidate_party_rk not in self.party_to_idx:
            return {'error': 'Candidate not found'}
        
        user = self.user_features[self.user_features['party_rk'] == user_party_rk].iloc[0]
        candidate = self.user_features[self.user_features['party_rk'] == candidate_party_rk].iloc[0]
        
        explanation = self._generate_explanation(user, candidate)
        match_score = self._calculate_match_score(user, candidate)
        
        return {
            'user_cluster': int(user.get('cluster', -1)),
            'candidate_cluster': int(candidate.get('cluster', -1)),
            'same_cluster': user.get('cluster') == candidate.get('cluster'),
            'match_score': match_score,
            'explanation': explanation,
            'compatibility_factors': self._get_compatibility_factors(user, candidate),
        }
    
    def _get_compatibility_factors(self, user: pd.Series, candidate: pd.Series) -> List[str]:
        """Возвращает факторы совместимости в безопасном формате."""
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
    
    def save(self, path: str = "models/recommender.joblib"):
        """Сохраняет рекомендательную систему."""
        Path(path).parent.mkdir(exist_ok=True)
        joblib.dump({
            'party_to_idx': self.party_to_idx,
            'idx_to_party': self.idx_to_party,
            'nn_model': self.nn_model,
            'feature_scaler': self.feature_scaler,
            'feature_cols': self.feature_cols,
        }, path)
        print(f"Рекомендательная система сохранена в {path}")
    
    def load(self, path: str = "models/recommender.joblib"):
        """Загружает рекомендательную систему."""
        data = joblib.load(path)
        self.party_to_idx = data['party_to_idx']
        self.idx_to_party = data['idx_to_party']
        self.nn_model = data['nn_model']
        self.feature_scaler = data['feature_scaler']
        self.feature_cols = data['feature_cols']


def run_recommender_demo(sample_size: int | None = None):
    """Демонстрация работы рекомендательной системы."""
    print("="*70)
    print("СИСТЕМА РЕКОМЕНДАЦИЙ")
    print("="*70)
    
    if sample_size is None:
        sample_size = resolve_sample_size(
            ("ML_RECOMMENDER_SAMPLE_SIZE", "ML_OFFLINE_SAMPLE_SIZE"),
            default=DEFAULT_OFFLINE_SAMPLE_SIZE,
        )

    with start_mlflow_run("recommender-build", tags={"stage": "recommender"}) as mlflow_run:
        recommender = DatingRecommender()
        recommender.load_data(sample_size=sample_size)

        # Тестируем на случайном пользователе
        test_user = recommender.user_features['party_rk'].iloc[0]
        print(f"\nТестовый пользователь: {test_user[:20]}...")

        # Получаем рекомендации
        print("\nПолучение рекомендаций...")
        recs = recommender.get_recommendations(test_user, n_recommendations=5)

        print(f"\nТоп-5 рекомендаций:")
        for i, rec in enumerate(recs, 1):
            print(f"{i}. Cluster {rec['cluster']}, Score: {rec['match_score']:.2f}")
            print(f"   Объяснение: {rec['explanation']}")

        # Информация о кластерах
        print("\nИнформация о кластерах:")
        visible_clusters = 0
        for cluster_id in range(8):
            info = recommender.get_cluster_info(cluster_id)
            if info:
                visible_clusters += 1
                print(f"  Кластер {cluster_id}: {info['size']:,} чел. ({info['size_pct']})")

        # Объяснение матча
        if len(recs) > 0:
            candidate = recs[0]['party_rk']
            print(f"\nОбъяснение совместимости с кандидатом {candidate[:20]}...:")
            explanation = recommender.explain_match(test_user, candidate)
            print(f"  Score: {explanation['match_score']:.2f}")
            print(f"  Факторы: {explanation['compatibility_factors']}")
            print(f"  Объяснение: {explanation['explanation']}")

        recommender.save()

        log_params(mlflow_run, {
            "sample_size": sample_size,
            "users_count": len(recommender.user_features),
            "feature_count": len(recommender.feature_cols),
        })
        log_metrics(mlflow_run, {
            "demo_top_1_score": recs[0]["match_score"] if recs else 0.0,
            "demo_top_5_mean_score": float(np.mean([rec["match_score"] for rec in recs])) if recs else 0.0,
            "visible_clusters": visible_clusters,
        })
        log_artifacts(mlflow_run, ["models/recommender.joblib"])

        return recommender


if __name__ == "__main__":
    recommender = run_recommender_demo()
