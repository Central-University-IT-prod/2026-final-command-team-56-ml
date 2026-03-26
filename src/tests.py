"""
Быстрые тесты для ML-компонента (без полной загрузки данных).
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from ml_service import MLService, Recommendation, MatchExplanation
from ranking_model import DatingRanker


def test_data_files_exist():
    """Проверка наличия файлов данных."""
    print("\n[TEST] Проверка файлов данных...")
    
    required_files = [
        "data/user_features.csv",
        "data/user_clusters.csv",
        "models/cluster_model.joblib",
        "models/recommender.joblib",
    ]
    
    for file in required_files:
        assert Path(file).exists(), f"Файл не найден: {file}"
        print(f"  ✓ {file}")
    
    print("  PASS: Все файлы данных существуют\n")


def test_data_integrity():
    """Проверка целостности данных."""
    print("[TEST] Проверка целостности данных...")
    
    # Загружаем признаки
    features = pd.read_csv("data/user_features.csv")
    clusters = pd.read_csv("data/user_clusters.csv")
    
    # Проверка размеров
    assert len(features) > 0, "Признаки пусты"
    assert len(clusters) > 0, "Кластеры пусты"
    print(f"  Признаков пользователей: {len(features):,}")
    print(f"  Кластеров: {len(clusters):,}")
    
    # Проверка колонок
    assert 'party_rk' in features.columns, "Нет party_rk в признаках"
    assert 'cluster' in clusters.columns, "Нет cluster в кластерах"
    print("  ✓ Все требуемые колонки присутствуют")
    
    # Проверка на пропуски
    null_clusters = clusters['cluster'].isnull().sum()
    assert null_clusters < len(clusters) * 0.01, f"Слишком много пропусков в cluster: {null_clusters}"
    print(f"  ✓ Пропуски в допустимых пределах: {null_clusters}")
    
    print("  PASS: Целостность данных подтверждена\n")


def test_cluster_distribution():
    """Проверка распределения кластеров."""
    print("[TEST] Проверка распределения кластеров...")
    
    clusters = pd.read_csv("data/user_clusters.csv")
    cluster_counts = clusters['cluster'].value_counts().sort_index()
    
    print(f"  Распределение по кластерам:")
    for cluster_id, count in cluster_counts.items():
        pct = count / len(clusters) * 100
        print(f"    Кластер {cluster_id}: {count:,} ({pct:.1f}%)")
    
    # Проверка что все кластеры заполнены
    assert len(cluster_counts) >= 5, "Слишком мало заполненных кластеров"
    print("  ✓ Кластеры заполнены")
    
    # Проверка что нет перекоса (>90% в одном кластере)
    max_pct = cluster_counts.max() / len(clusters) * 100
    assert max_pct < 90, f"Перекос в распределении: {max_pct:.1f}%"
    print(f"  ✓ Распределение сбалансировано (макс: {max_pct:.1f}%)")
    
    print("  PASS: Распределение кластеров корректно\n")


def test_model_files():
    """Проверка файлов моделей."""
    print("[TEST] Проверка файлов моделей...")
    
    import joblib
    
    # Загружаем модель кластеризации
    cluster_model = joblib.load("models/cluster_model.joblib")
    assert 'model' in cluster_model or 'cluster_profiles' in cluster_model
    print("  ✓ Модель кластеризации загружена")
    
    # Загружаем рекомендательную систему
    recommender = joblib.load("models/recommender.joblib")
    assert 'party_to_idx' in recommender
    assert 'nn_model' in recommender
    print("  ✓ Рекомендательная система загружена")
    
    print("  PASS: Модели корректно сохранены\n")


def test_recommendation_logic():
    """Проверка логики рекомендаций на выборке."""
    print("[TEST] Проверка логики рекомендаций...")
    
    # Загружаем выборку для теста
    features = pd.read_csv("data/user_features.csv", nrows=1000)
    clusters = pd.read_csv("data/user_clusters.csv", nrows=1000)
    
    # Проверка что match_score в диапазоне
    from ml_service import MLService
    service = MLService()
    
    # Тестовые данные
    test_user = pd.Series({
        'cluster': 1,
        'avg_transactions_per_day': 2.0,
        'category_diversity': 0.3
    })
    
    candidate1 = pd.Series({
        'cluster': 1,
        'avg_transactions_per_day': 2.1,
        'category_diversity': 0.28
    })
    
    candidate2 = pd.Series({
        'cluster': 3,
        'avg_transactions_per_day': 5.0,
        'category_diversity': 0.8
    })
    
    score1 = service._calculate_match_score(test_user, candidate1)
    score2 = service._calculate_match_score(test_user, candidate2)
    
    assert 0 <= score1 <= 1, f"score1 вне диапазона: {score1}"
    assert 0 <= score2 <= 1, f"score2 вне диапазона: {score2}"
    print(f"  ✓ Match score в диапазоне: {score1:.2f}, {score2:.2f}")
    
    # Проверка что похожие пользователи имеют higher score
    assert score1 > score2, f"Похожие пользователи должны иметь higher score: {score1} vs {score2}"
    print(f"  ✓ Логика scoring корректна")
    
    # Проверка объяснений
    explanation = service._generate_explanation(test_user, candidate1)
    assert len(explanation) > 0, "Объяснение пустое"
    assert 'transaction' not in explanation.lower(), "Объяснение содержит чувствительные данные"
    print(f"  ✓ Объяснения безопасны: '{explanation[:50]}...'")
    
    print("  PASS: Логика рекомендаций корректна\n")


def test_privacy_safety():
    """Проверка безопасности и приватности."""
    print("[TEST] Проверка безопасности и приватности...")
    
    from ml_service import MLService
    service = MLService()
    
    # Тестовые данные
    test_user = pd.Series({
        'cluster': 1,
        'avg_transactions_per_day': 2.0,
        'category_diversity': 0.3
    })
    
    candidate = pd.Series({
        'cluster': 1,
        'avg_transactions_per_day': 2.1,
        'category_diversity': 0.28
    })
    
    explanation = service._generate_explanation(test_user, candidate)
    
    # Проверка на отсутствие чувствительных данных
    sensitive_words = [
        'transaction', 'merchant', 'сумма', 'руб', 'трата',
        'покупка', 'магазин', ' mcc', 'код'
    ]
    
    for word in sensitive_words:
        assert word not in explanation.lower(), f"Объяснение содержит '{word}': {explanation}"
    
    print("  ✓ Объяснения не содержат чувствительных данных")
    
    # Проверка что объяснения понятные
    assert len(explanation) >= 10, "Объяснение слишком короткое"
    assert len(explanation) <= 200, "Объяснение слишком длинное"
    print(f"  ✓ Длина объяснения корректна: {len(explanation)} симв.")
    
    print("  PASS: Приватность и безопасность подтверждены\n")


def test_ranked_candidate_ids():
    """Проверка backend-friendly списка candidate_id из ranker."""
    print("[TEST] Проверка ранжированного списка ID...")

    ranker = DatingRanker()
    ranker.user_features = pd.DataFrame([
        {
            'party_rk': 'user_1',
            'cluster': 1,
            'transactions': 10,
            'categories': 4,
            'merchants': 6,
            'active_days': 5,
            'mcc_codes': 4,
            'avg_transactions_per_day': 2.0,
            'category_diversity': 0.20,
            'active_day_ratio': 0.18,
            'day_activity_ratio': 0.80,
            'weekend_activity_ratio': 0.20,
            'evening_activity_ratio': 0.30,
            'night_activity_ratio': 0.02,
            'hourly_entropy': 0.45,
            'peak_hour': 18,
            'peak_hour_share': 0.28,
            'lifestyle_home_family': 0.45,
            'lifestyle_entertainment': 0.15,
            'lifestyle_active': 0.20,
            'lifestyle_self_care': 0.10,
            'routine_score': 0.72,
            'social_score': 0.24,
            'homebody_score': 0.66,
            'commuter_score': 0.38,
            'nightlife_score': 0.12,
            'exploration_score': 0.31,
            'top1_merchant_share': 0.22,
            'top3_merchant_share': 0.41,
            'merchant_krasnoe_beloe_share': 0.14,
            'merchant_yandexgo_share': 0.05,
            'merchant_ozon_share': 0.03,
            'supermarkets_share': 0.40,
            'fast_food_share': 0.10,
            'transport_share': 0.15,
            'fuel_share': 0.05,
            'restaurants_share': 0.08,
            'pharmacies_share': 0.07,
            'entertainment_share': 0.04,
        },
        {
            'party_rk': 'user_2',
            'cluster': 1,
            'transactions': 11,
            'categories': 4,
            'merchants': 6,
            'active_days': 5,
            'mcc_codes': 4,
            'avg_transactions_per_day': 2.2,
            'category_diversity': 0.22,
            'active_day_ratio': 0.19,
            'day_activity_ratio': 0.78,
            'weekend_activity_ratio': 0.22,
            'evening_activity_ratio': 0.35,
            'night_activity_ratio': 0.03,
            'hourly_entropy': 0.49,
            'peak_hour': 19,
            'peak_hour_share': 0.25,
            'lifestyle_home_family': 0.42,
            'lifestyle_entertainment': 0.18,
            'lifestyle_active': 0.21,
            'lifestyle_self_care': 0.11,
            'routine_score': 0.69,
            'social_score': 0.28,
            'homebody_score': 0.61,
            'commuter_score': 0.40,
            'nightlife_score': 0.16,
            'exploration_score': 0.35,
            'top1_merchant_share': 0.20,
            'top3_merchant_share': 0.39,
            'merchant_krasnoe_beloe_share': 0.12,
            'merchant_yandexgo_share': 0.06,
            'merchant_ozon_share': 0.04,
            'supermarkets_share': 0.38,
            'fast_food_share': 0.11,
            'transport_share': 0.16,
            'fuel_share': 0.04,
            'restaurants_share': 0.10,
            'pharmacies_share': 0.05,
            'entertainment_share': 0.06,
        },
        {
            'party_rk': 'user_3',
            'cluster': 3,
            'transactions': 30,
            'categories': 2,
            'merchants': 2,
            'active_days': 2,
            'mcc_codes': 2,
            'avg_transactions_per_day': 15.0,
            'category_diversity': 0.05,
            'active_day_ratio': 0.05,
            'day_activity_ratio': 0.20,
            'weekend_activity_ratio': 0.70,
            'evening_activity_ratio': 0.70,
            'night_activity_ratio': 0.35,
            'hourly_entropy': 0.88,
            'peak_hour': 23,
            'peak_hour_share': 0.15,
            'lifestyle_home_family': 0.10,
            'lifestyle_entertainment': 0.60,
            'lifestyle_active': 0.05,
            'lifestyle_self_care': 0.02,
            'routine_score': 0.18,
            'social_score': 0.74,
            'homebody_score': 0.14,
            'commuter_score': 0.08,
            'nightlife_score': 0.69,
            'exploration_score': 0.81,
            'top1_merchant_share': 0.08,
            'top3_merchant_share': 0.14,
            'merchant_krasnoe_beloe_share': 0.00,
            'merchant_yandexgo_share': 0.01,
            'merchant_ozon_share': 0.00,
            'supermarkets_share': 0.05,
            'fast_food_share': 0.40,
            'transport_share': 0.02,
            'fuel_share': 0.00,
            'restaurants_share': 0.35,
            'pharmacies_share': 0.00,
            'entertainment_share': 0.32,
        },
    ])

    ranker.party_to_idx = {
        user_id: idx for idx, user_id in enumerate(ranker.user_features['party_rk'])
    }
    ranker.idx_to_party = {
        idx: user_id for user_id, idx in ranker.party_to_idx.items()
    }
    ranker.model = None
    ranker._build_index()
    ranker.is_loaded = True

    candidate_ids = ranker.get_ranked_candidate_ids('user_1', limit=2)

    assert candidate_ids == ['user_2', 'user_3'], f"Неожиданный порядок кандидатов: {candidate_ids}"
    print(f"  ✓ Отсортированные ID: {candidate_ids}")
    print("  PASS: Ранжированный список ID корректен\n")


def test_pairwise_similarity_features():
    """Проверка pairwise compatibility-фичей новой MVP-модели."""
    print("[TEST] Проверка pairwise similarity фичей...")

    ranker = DatingRanker()
    user = pd.Series({
        'party_rk': 'user_1',
        'cluster': 1,
        'transactions': 12,
        'categories': 5,
        'merchants': 8,
        'active_days': 6,
        'mcc_codes': 5,
        'avg_transactions_per_day': 2.0,
        'category_diversity': 0.25,
        'active_day_ratio': 0.20,
        'day_activity_ratio': 0.80,
        'weekend_activity_ratio': 0.20,
        'evening_activity_ratio': 0.30,
        'night_activity_ratio': 0.02,
        'hourly_entropy': 0.40,
        'peak_hour': 18,
        'peak_hour_share': 0.30,
        'lifestyle_home_family': 0.50,
        'lifestyle_entertainment': 0.15,
        'lifestyle_active': 0.20,
        'lifestyle_self_care': 0.10,
        'routine_score': 0.75,
        'social_score': 0.22,
        'homebody_score': 0.68,
        'commuter_score': 0.34,
        'nightlife_score': 0.10,
        'exploration_score': 0.28,
        'top1_merchant_share': 0.24,
        'top3_merchant_share': 0.43,
        'merchant_krasnoe_beloe_share': 0.15,
        'merchant_yandexgo_share': 0.04,
        'merchant_ozon_share': 0.02,
        'supermarkets_share': 0.42,
        'fast_food_share': 0.08,
        'transport_share': 0.14,
        'fuel_share': 0.04,
        'restaurants_share': 0.07,
        'pharmacies_share': 0.06,
        'entertainment_share': 0.03,
    })

    similar_candidate = pd.Series({
        'party_rk': 'user_2',
        'cluster': 1,
        'transactions': 13,
        'categories': 5,
        'merchants': 9,
        'active_days': 6,
        'mcc_codes': 5,
        'avg_transactions_per_day': 2.2,
        'category_diversity': 0.24,
        'active_day_ratio': 0.19,
        'day_activity_ratio': 0.77,
        'weekend_activity_ratio': 0.22,
        'evening_activity_ratio': 0.34,
        'night_activity_ratio': 0.03,
        'hourly_entropy': 0.45,
        'peak_hour': 19,
        'peak_hour_share': 0.27,
        'lifestyle_home_family': 0.46,
        'lifestyle_entertainment': 0.18,
        'lifestyle_active': 0.22,
        'lifestyle_self_care': 0.09,
        'routine_score': 0.71,
        'social_score': 0.27,
        'homebody_score': 0.62,
        'commuter_score': 0.38,
        'nightlife_score': 0.14,
        'exploration_score': 0.34,
        'top1_merchant_share': 0.21,
        'top3_merchant_share': 0.40,
        'merchant_krasnoe_beloe_share': 0.12,
        'merchant_yandexgo_share': 0.06,
        'merchant_ozon_share': 0.03,
        'supermarkets_share': 0.39,
        'fast_food_share': 0.10,
        'transport_share': 0.16,
        'fuel_share': 0.03,
        'restaurants_share': 0.09,
        'pharmacies_share': 0.05,
        'entertainment_share': 0.05,
    })

    different_candidate = pd.Series({
        'party_rk': 'user_3',
        'cluster': 3,
        'transactions': 25,
        'categories': 2,
        'merchants': 3,
        'active_days': 2,
        'mcc_codes': 2,
        'avg_transactions_per_day': 12.5,
        'category_diversity': 0.06,
        'active_day_ratio': 0.05,
        'day_activity_ratio': 0.18,
        'weekend_activity_ratio': 0.72,
        'evening_activity_ratio': 0.74,
        'night_activity_ratio': 0.38,
        'hourly_entropy': 0.91,
        'peak_hour': 23,
        'peak_hour_share': 0.16,
        'lifestyle_home_family': 0.09,
        'lifestyle_entertainment': 0.58,
        'lifestyle_active': 0.04,
        'lifestyle_self_care': 0.03,
        'routine_score': 0.17,
        'social_score': 0.77,
        'homebody_score': 0.13,
        'commuter_score': 0.06,
        'nightlife_score': 0.71,
        'exploration_score': 0.83,
        'top1_merchant_share': 0.07,
        'top3_merchant_share': 0.13,
        'merchant_krasnoe_beloe_share': 0.00,
        'merchant_yandexgo_share': 0.01,
        'merchant_ozon_share': 0.00,
        'supermarkets_share': 0.06,
        'fast_food_share': 0.38,
        'transport_share': 0.03,
        'fuel_share': 0.00,
        'restaurants_share': 0.36,
        'pharmacies_share': 0.00,
        'entertainment_share': 0.34,
    })

    similar_features = ranker._compute_single_pair_features(user, similar_candidate)
    different_features = ranker._compute_single_pair_features(user, different_candidate)

    assert similar_features['category_pattern_similarity'] > different_features['category_pattern_similarity']
    assert similar_features['merchant_pattern_similarity'] > different_features['merchant_pattern_similarity']
    assert similar_features['time_pattern_similarity'] > different_features['time_pattern_similarity']
    assert similar_features['lifestyle_pattern_similarity'] > different_features['lifestyle_pattern_similarity']

    scores = ranker._heuristic_score(pd.DataFrame([similar_features, different_features]))
    assert scores[0] > scores[1], f"Ожидалось, что похожий кандидат будет выше: {scores}"
    print(f"  ✓ Similarity-фичи и heuristic score различают похожий и непохожий профиль")
    print("  PASS: Pairwise similarity фичи корректны\n")


def test_ranker_returns_explanation():
    """Проверка, что ranker возвращает explanation и breakdown для API."""
    print("[TEST] Проверка explanation у ranker...")

    ranker = DatingRanker()
    ranker.user_features = pd.DataFrame([
        {
            'party_rk': 'user_1',
            'cluster': 1,
            'transactions': 10,
            'categories': 4,
            'merchants': 6,
            'active_days': 5,
            'mcc_codes': 4,
            'avg_transactions_per_day': 2.0,
            'category_diversity': 0.20,
            'active_day_ratio': 0.18,
            'top1_merchant_share': 0.22,
            'top3_merchant_share': 0.41,
            'merchant_krasnoe_beloe_share': 0.14,
            'merchant_yandexgo_share': 0.05,
            'day_activity_ratio': 0.80,
            'weekend_activity_ratio': 0.20,
            'evening_activity_ratio': 0.30,
            'night_activity_ratio': 0.02,
            'hourly_entropy': 0.45,
            'peak_hour': 18,
            'peak_hour_share': 0.28,
            'lifestyle_home_family': 0.45,
            'lifestyle_entertainment': 0.15,
            'lifestyle_active': 0.20,
            'lifestyle_self_care': 0.10,
            'routine_score': 0.72,
            'social_score': 0.24,
            'homebody_score': 0.66,
            'commuter_score': 0.38,
            'nightlife_score': 0.12,
            'exploration_score': 0.31,
            'supermarkets_share': 0.40,
            'fast_food_share': 0.10,
            'transport_share': 0.15,
            'fuel_share': 0.05,
            'restaurants_share': 0.08,
            'pharmacies_share': 0.07,
            'entertainment_share': 0.04,
        },
        {
            'party_rk': 'user_2',
            'cluster': 1,
            'transactions': 11,
            'categories': 4,
            'merchants': 6,
            'active_days': 5,
            'mcc_codes': 4,
            'avg_transactions_per_day': 2.2,
            'category_diversity': 0.22,
            'active_day_ratio': 0.19,
            'top1_merchant_share': 0.20,
            'top3_merchant_share': 0.39,
            'merchant_krasnoe_beloe_share': 0.12,
            'merchant_yandexgo_share': 0.06,
            'day_activity_ratio': 0.78,
            'weekend_activity_ratio': 0.22,
            'evening_activity_ratio': 0.35,
            'night_activity_ratio': 0.03,
            'hourly_entropy': 0.49,
            'peak_hour': 19,
            'peak_hour_share': 0.25,
            'lifestyle_home_family': 0.42,
            'lifestyle_entertainment': 0.18,
            'lifestyle_active': 0.21,
            'lifestyle_self_care': 0.11,
            'routine_score': 0.69,
            'social_score': 0.28,
            'homebody_score': 0.61,
            'commuter_score': 0.40,
            'nightlife_score': 0.16,
            'exploration_score': 0.35,
            'supermarkets_share': 0.38,
            'fast_food_share': 0.11,
            'transport_share': 0.16,
            'fuel_share': 0.04,
            'restaurants_share': 0.10,
            'pharmacies_share': 0.05,
            'entertainment_share': 0.06,
        },
    ])

    ranker.party_to_idx = {
        user_id: idx for idx, user_id in enumerate(ranker.user_features['party_rk'])
    }
    ranker.idx_to_party = {
        idx: user_id for user_id, idx in ranker.party_to_idx.items()
    }
    ranker.model = None
    ranker._build_index()
    ranker.is_loaded = True

    recs = ranker.get_recommendations_with_ranking('user_1', limit=1)

    assert len(recs) == 1
    assert recs[0]['candidate_id'] == 'user_2'
    assert recs[0]['explanation']
    assert 'score_breakdown' in recs[0]
    assert recs[0]['score_breakdown']['category_similarity'] > 0
    print("  ✓ Ranker возвращает explanation и breakdown")
    print("  PASS: Explanation контракт корректен\n")


def run_all_tests():
    """Запускает все тесты."""
    print("="*70)
    print("БЫСТРЫЕ ТЕСТЫ ML-КОМПОНЕНТА")
    print("="*70)
    
    tests = [
        test_data_files_exist,
        test_data_integrity,
        test_cluster_distribution,
        test_model_files,
        test_recommendation_logic,
        test_privacy_safety,
        test_ranked_candidate_ids,
        test_pairwise_similarity_features,
        test_ranker_returns_explanation,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"  FAIL: {e}\n")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {e}\n")
            failed += 1
    
    print("="*70)
    print(f"РЕЗУЛЬТАТЫ: {passed} passed, {failed} failed")
    print("="*70)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
