import builtins
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from backend_event_store import BackendEventStore
from clustering import UserClusterModel
from ranking_model import DatingRanker


def _quality_row(
    party_rk: str,
    cluster: int,
    category_similarity_bias: float = 0.0,
    merchant_similarity_bias: float = 0.0,
    time_similarity_bias: float = 0.0,
) -> dict:
    return {
        "party_rk": party_rk,
        "cluster": cluster,
        "transactions": 12.0 + category_similarity_bias,
        "categories": 5.0,
        "merchants": 8.0,
        "active_days": 6.0,
        "mcc_codes": 5.0,
        "avg_transactions_per_day": 2.0 + category_similarity_bias * 0.1,
        "category_diversity": 0.25,
        "active_day_ratio": 0.20,
        "day_activity_ratio": 0.75 + time_similarity_bias * 0.05,
        "weekend_activity_ratio": 0.20,
        "evening_activity_ratio": 0.30 + time_similarity_bias * 0.05,
        "night_activity_ratio": 0.03,
        "hourly_entropy": 0.40,
        "peak_hour": 18.0,
        "peak_hour_share": 0.28,
        "top1_merchant_share": 0.22,
        "top3_merchant_share": 0.40,
        "lifestyle_home_family": 0.44,
        "lifestyle_entertainment": 0.18,
        "lifestyle_active": 0.20,
        "lifestyle_self_care": 0.10,
        "lifestyle_tech": 0.06,
        "lifestyle_travel": 0.01,
        "lifestyle_sport": 0.01,
        "routine_score": 0.70,
        "social_score": 0.24,
        "homebody_score": 0.63,
        "commuter_score": 0.38,
        "nightlife_score": 0.12,
        "exploration_score": 0.31,
        "supermarkets_share": 0.38 + category_similarity_bias * 0.03,
        "fast_food_share": 0.10,
        "transport_share": 0.15,
        "fuel_share": 0.04,
        "restaurants_share": 0.09 + category_similarity_bias * 0.02,
        "pharmacies_share": 0.05,
        "entertainment_share": 0.05 + time_similarity_bias * 0.01,
        "merchant_local_share": 0.12 + merchant_similarity_bias * 0.03,
        "merchant_yandexgo_share": 0.06 + merchant_similarity_bias * 0.02,
        "merchant_ozon_share": 0.04,
    }


def _ranking_train_frame() -> pd.DataFrame:
    ranker = DatingRanker()
    rows = []
    labels = []
    qids = []

    for user_id in ("u1", "u2", "u3"):
        rows.append(
            {
                **{col: 0.0 for col in ranker.FEATURE_COLUMNS},
                "same_cluster": 1.0,
                "activity_diff": 0.05,
                "activity_ratio": 0.95,
                "diversity_diff": 0.02,
                "merchants_diff": 0.20,
                "user_mcc_diversity": 5.0,
                "candidate_mcc_diversity": 5.0,
                "user_day_ratio": 0.76,
                "candidate_day_ratio": 0.74,
                "user_weekend_ratio": 0.22,
                "candidate_weekend_ratio": 0.21,
                "user_home_family": 0.42,
                "candidate_home_family": 0.43,
                "user_entertainment": 0.19,
                "candidate_entertainment": 0.20,
                "user_active": 0.21,
                "candidate_active": 0.20,
                "user_self_care": 0.11,
                "candidate_self_care": 0.10,
                "cosine_similarity": 0.93,
                "euclidean_distance": 0.08,
                "category_pattern_similarity": 0.92,
                "merchant_pattern_similarity": 0.86,
                "time_pattern_similarity": 0.88,
                "lifestyle_pattern_similarity": 0.90,
                "lifestyle_score_similarity": 0.87,
                "diversity_profile_similarity": 0.82,
                "category_share_jaccard": 0.75,
                "merchant_share_jaccard": 0.68,
                "weekend_diff": 0.02,
                "evening_diff": 0.04,
                "night_diff": 0.01,
                "active_day_ratio_diff": 0.02,
                "hourly_entropy_diff": 0.04,
                "peak_hour_diff_norm": 0.03,
                "routine_diff": 0.03,
                "social_diff": 0.04,
                "homebody_diff": 0.03,
                "commuter_diff": 0.05,
                "nightlife_diff": 0.02,
                "exploration_diff": 0.04,
                "user_like_rate": 0.45,
                "candidate_like_rate": 0.40,
                "user_response_rate": 0.34,
                "candidate_response_rate": 0.42,
                "candidate_popularity_score": 0.48,
                "candidate_freshness_score": 0.84,
                "pair_impression_count": 3.0,
                "pair_like_count": 1.0,
                "pair_dislike_count": 0.0,
                "pair_match_count": 1.0,
                "pair_chat_start_count": 1.0,
                "pair_reply_count": 1.0,
                "candidate_liked_user": 1.0,
                "mutual_like": 1.0,
                "blocked_by_any_side": 0.0,
                "reported_by_any_side": 0.0,
            }
        )
        labels.append(5.0)
        qids.append(user_id)

        rows.append(
            {
                **{col: 0.0 for col in ranker.FEATURE_COLUMNS},
                "same_cluster": 0.0,
                "activity_diff": 4.5,
                "activity_ratio": 0.20,
                "diversity_diff": 0.70,
                "merchants_diff": 4.5,
                "user_mcc_diversity": 5.0,
                "candidate_mcc_diversity": 1.0,
                "user_day_ratio": 0.76,
                "candidate_day_ratio": 0.18,
                "user_weekend_ratio": 0.22,
                "candidate_weekend_ratio": 0.78,
                "user_home_family": 0.42,
                "candidate_home_family": 0.08,
                "user_entertainment": 0.19,
                "candidate_entertainment": 0.62,
                "user_active": 0.21,
                "candidate_active": 0.04,
                "user_self_care": 0.11,
                "candidate_self_care": 0.01,
                "cosine_similarity": 0.12,
                "euclidean_distance": 1.95,
                "category_pattern_similarity": 0.16,
                "merchant_pattern_similarity": 0.08,
                "time_pattern_similarity": 0.12,
                "lifestyle_pattern_similarity": 0.10,
                "lifestyle_score_similarity": 0.14,
                "diversity_profile_similarity": 0.20,
                "category_share_jaccard": 0.00,
                "merchant_share_jaccard": 0.00,
                "weekend_diff": 0.56,
                "evening_diff": 0.50,
                "night_diff": 0.22,
                "active_day_ratio_diff": 0.42,
                "hourly_entropy_diff": 0.52,
                "peak_hour_diff_norm": 0.35,
                "routine_diff": 0.60,
                "social_diff": 0.58,
                "homebody_diff": 0.64,
                "commuter_diff": 0.34,
                "nightlife_diff": 0.55,
                "exploration_diff": 0.57,
                "user_like_rate": 0.45,
                "candidate_like_rate": 0.05,
                "user_response_rate": 0.34,
                "candidate_response_rate": 0.02,
                "candidate_popularity_score": 0.04,
                "candidate_freshness_score": 0.08,
                "pair_impression_count": 2.0,
                "pair_like_count": 0.0,
                "pair_dislike_count": 1.0,
                "pair_match_count": 0.0,
                "pair_chat_start_count": 0.0,
                "pair_reply_count": 0.0,
                "candidate_liked_user": 0.0,
                "mutual_like": 0.0,
                "blocked_by_any_side": 1.0,
                "reported_by_any_side": 0.0,
            }
        )
        labels.append(0.0)
        qids.append(user_id)

    return pd.DataFrame(rows), np.array(labels, dtype=float), qids


def test_clustering_quality_on_separable_data():
    rng = np.random.default_rng(42)
    cluster_a = rng.normal(loc=0.0, scale=0.20, size=(80, 4))
    cluster_b = rng.normal(loc=4.0, scale=0.20, size=(80, 4))
    cluster_c = rng.normal(loc=8.0, scale=0.20, size=(80, 4))
    X = np.vstack([cluster_a, cluster_b, cluster_c]).astype(np.float32)

    model = UserClusterModel(n_clusters=3)
    metrics = model.fit(X, feature_names=["f1", "f2", "f3", "f4"])

    assert metrics["silhouette"] > 0.75
    assert metrics["davies_bouldin"] < 0.35


def test_ranking_model_learns_high_ndcg_on_easy_supervised_pairs(monkeypatch):
    ranker = DatingRanker()
    X, y, qids = _ranking_train_frame()

    original_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "xgboost":
            raise ImportError("force sklearn fallback in test")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    ranker.train(X, y, qids)

    predictions = ranker.model.predict(X[ranker.FEATURE_COLUMNS])
    ndcg = ranker._compute_ndcg(y, predictions, qids)

    assert ndcg >= 0.95
    assert predictions[y == 5.0].mean() > predictions[y == 0.0].mean()


def test_generate_training_data_uses_backend_interaction_labels(tmp_path: Path):
    ranker = DatingRanker()
    ranker.user_features = pd.DataFrame(
        [
            _quality_row("user_a", 1, category_similarity_bias=0.1, merchant_similarity_bias=0.1, time_similarity_bias=0.1),
            _quality_row("user_b", 1, category_similarity_bias=0.2, merchant_similarity_bias=0.2, time_similarity_bias=0.2),
            _quality_row("user_c", 2, category_similarity_bias=-0.1, merchant_similarity_bias=-0.1, time_similarity_bias=-0.1),
        ]
    )
    ranker.party_to_idx = {
        party: idx for idx, party in enumerate(ranker.user_features["party_rk"])
    }
    ranker.idx_to_party = {
        idx: party for party, idx in ranker.party_to_idx.items()
    }
    ranker.backend_event_store = BackendEventStore(
        state_path=str(tmp_path / "backend_state.joblib"),
        events_path=str(tmp_path / "backend_events.jsonl"),
    )
    ranker.backend_event_store.load()
    ranker.backend_event_store.record_event("impression", "user_a", "user_b")
    ranker.backend_event_store.record_event("like", "user_a", "user_b")
    ranker.backend_event_store.record_event("like", "user_b", "user_a")
    ranker.backend_event_store.record_event("match", "user_a", "user_b")
    ranker.backend_event_store.record_event("chat_start", "user_a", "user_b")
    ranker.backend_event_store.record_event("reply", "user_b", "user_a")

    X, y, qids = ranker.generate_training_data(n_samples=10)

    assert len(X) >= 2
    assert "mutual_like" in X.columns
    assert max(y) == 5.0
    assert "user_a" in qids


def test_generate_training_data_respects_requested_sample_count_without_backend_labels():
    ranker = DatingRanker()
    ranker.user_features = pd.DataFrame(
        [
            _quality_row(
                party_rk=f"user_{idx}",
                cluster=idx % 3,
                category_similarity_bias=idx * 0.01,
                merchant_similarity_bias=idx * 0.01,
                time_similarity_bias=idx * 0.01,
            )
            for idx in range(30)
        ]
    )
    ranker.party_to_idx = {
        party: idx for idx, party in enumerate(ranker.user_features["party_rk"])
    }
    ranker.idx_to_party = {
        idx: party for party, idx in ranker.party_to_idx.items()
    }
    ranker._build_index()

    X, y, qids = ranker.generate_training_data(n_samples=40)

    assert len(X) == 40
    assert len(y) == 40
    assert len(qids) == 40


def test_backend_block_signal_pushes_candidate_down(tmp_path: Path):
    ranker = DatingRanker()
    ranker.user_features = pd.DataFrame(
        [
            _quality_row("user_main", 1, 0.1, 0.1, 0.1),
            _quality_row("safe_candidate", 1, 0.1, 0.1, 0.1),
            _quality_row("blocked_candidate", 1, 0.1, 0.1, 0.1),
        ]
    )
    ranker.party_to_idx = {
        party: idx for idx, party in enumerate(ranker.user_features["party_rk"])
    }
    ranker.idx_to_party = {
        idx: party for party, idx in ranker.party_to_idx.items()
    }
    ranker.is_loaded = True
    ranker.model = None
    ranker.backend_event_store = BackendEventStore(
        state_path=str(tmp_path / "backend_state.joblib"),
        events_path=str(tmp_path / "backend_events.jsonl"),
    )
    ranker.backend_event_store.load()
    ranker.backend_event_store.record_event("block", "user_main", "blocked_candidate")

    ranked = ranker.rank_candidates("user_main", ["blocked_candidate", "safe_candidate"], top_k=2)

    assert ranked[0]["candidate_id"] == "safe_candidate"
    assert ranked[1]["candidate_id"] == "blocked_candidate"
    assert ranked[1]["score_breakdown"]["history_penalty"] < 0


def test_rank_candidates_returns_structured_interpretability(tmp_path: Path):
    ranker = DatingRanker()
    ranker.user_features = pd.DataFrame(
        [
            _quality_row("user_main", 1, 0.10, 0.10, 0.10),
            _quality_row("compatible_candidate", 1, 0.10, 0.10, 0.10),
            _quality_row("mismatch_candidate", 2, -0.10, -0.10, -0.10),
        ]
    )
    ranker.party_to_idx = {
        party: idx for idx, party in enumerate(ranker.user_features["party_rk"])
    }
    ranker.idx_to_party = {
        idx: party for party, idx in ranker.party_to_idx.items()
    }
    ranker.is_loaded = True
    ranker.model = None
    ranker.backend_event_store = BackendEventStore(
        state_path=str(tmp_path / "backend_state.joblib"),
        events_path=str(tmp_path / "backend_events.jsonl"),
    )
    ranker.backend_event_store.load()
    ranker.backend_event_store.record_event("block", "user_main", "mismatch_candidate")

    ranked = ranker.rank_candidates("user_main", ["compatible_candidate", "mismatch_candidate"], top_k=2)

    best = ranked[0]
    worst = ranked[1]

    assert best["candidate_id"] == "compatible_candidate"
    assert best["matched_categories"]
    assert best["matched_time_patterns"]
    assert best["matched_lifestyle_signals"]
    assert best["top_signal_components"]
    assert 0.0 <= best["confidence_score"] <= 1.0
    assert best["confidence_level"] in {"low", "medium", "high"}
    assert any("совпадение" in component for component in best["top_signal_components"])
    assert worst["caution_flags"]
