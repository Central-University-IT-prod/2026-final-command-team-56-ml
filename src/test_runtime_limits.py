import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from ranking_model import DatingRanker
from runtime_limits import read_cluster_csv_optimized, read_feature_csv_optimized


def test_read_feature_csv_optimized_supports_sampling(tmp_path: Path):
    features_path = tmp_path / "user_features.csv"
    df = pd.DataFrame(
        {
            "party_rk": [f"user_{idx}" for idx in range(100)],
            "transactions": [float(idx) for idx in range(100)],
            "categories": [float(idx % 5) for idx in range(100)],
        }
    )
    df.to_csv(features_path, index=False)

    sampled = read_feature_csv_optimized(features_path, sample_size=15)

    assert len(sampled) == 15
    assert str(sampled["party_rk"].dtype) == "string"
    assert str(sampled["transactions"].dtype) == "float32"


def test_read_cluster_csv_optimized_supports_sampling(tmp_path: Path):
    clusters_path = tmp_path / "user_clusters.csv"
    df = pd.DataFrame(
        {
            "party_rk": [f"user_{idx}" for idx in range(80)],
            "cluster": [idx % 4 for idx in range(80)],
        }
    )
    df.to_csv(clusters_path, index=False)

    sampled = read_cluster_csv_optimized(clusters_path, sample_size=12)

    assert len(sampled) == 12
    assert str(sampled["party_rk"].dtype) == "string"
    assert "Int" in str(sampled["cluster"].dtype)


def test_ranking_load_data_uses_sample_size(tmp_path: Path):
    features_path = tmp_path / "user_features.csv"
    clusters_path = tmp_path / "user_clusters.csv"

    features = pd.DataFrame(
        {
            "party_rk": [f"user_{idx}" for idx in range(60)],
            "transactions": [10.0 + idx for idx in range(60)],
            "categories": [5.0 for _ in range(60)],
            "merchants": [6.0 for _ in range(60)],
            "active_days": [7.0 for _ in range(60)],
            "mcc_codes": [4.0 for _ in range(60)],
            "avg_transactions_per_day": [1.5 for _ in range(60)],
            "category_diversity": [0.3 for _ in range(60)],
            "active_day_ratio": [0.2 for _ in range(60)],
            "day_activity_ratio": [0.7 for _ in range(60)],
            "weekend_activity_ratio": [0.2 for _ in range(60)],
            "evening_activity_ratio": [0.3 for _ in range(60)],
            "night_activity_ratio": [0.05 for _ in range(60)],
            "hourly_entropy": [0.4 for _ in range(60)],
            "peak_hour": [18.0 for _ in range(60)],
            "peak_hour_share": [0.2 for _ in range(60)],
            "top1_merchant_share": [0.2 for _ in range(60)],
            "top3_merchant_share": [0.4 for _ in range(60)],
            "lifestyle_home_family": [0.3 for _ in range(60)],
            "lifestyle_entertainment": [0.2 for _ in range(60)],
            "lifestyle_active": [0.2 for _ in range(60)],
            "lifestyle_self_care": [0.1 for _ in range(60)],
            "lifestyle_tech": [0.1 for _ in range(60)],
            "lifestyle_travel": [0.05 for _ in range(60)],
            "lifestyle_sport": [0.05 for _ in range(60)],
            "routine_score": [0.3 for _ in range(60)],
            "social_score": [0.2 for _ in range(60)],
            "homebody_score": [0.2 for _ in range(60)],
            "commuter_score": [0.1 for _ in range(60)],
            "nightlife_score": [0.1 for _ in range(60)],
            "exploration_score": [0.1 for _ in range(60)],
            "supermarkets_share": [0.3 for _ in range(60)],
            "fast_food_share": [0.1 for _ in range(60)],
            "transport_share": [0.1 for _ in range(60)],
            "fuel_share": [0.1 for _ in range(60)],
            "restaurants_share": [0.1 for _ in range(60)],
            "pharmacies_share": [0.1 for _ in range(60)],
            "entertainment_share": [0.1 for _ in range(60)],
        }
    )
    clusters = pd.DataFrame(
        {
            "party_rk": [f"user_{idx}" for idx in range(60)],
            "cluster": [idx % 3 for idx in range(60)],
        }
    )

    features.to_csv(features_path, index=False)
    clusters.to_csv(clusters_path, index=False)

    ranker = DatingRanker()
    ranker.load_data(
        features_path=str(features_path),
        clusters_path=str(clusters_path),
        sample_size=20,
    )

    assert len(ranker.user_features) == 20
    assert len(ranker.party_to_idx) == 20
    assert ranker.retrieval_matrix_scaled.shape[0] == 20
