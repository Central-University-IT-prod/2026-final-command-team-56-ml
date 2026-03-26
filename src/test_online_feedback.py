import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from ranking_model import DatingRanker


def _row(party_rk: str, cluster: int, fast_food: float, supermarkets: float) -> dict:
    return {
        "party_rk": party_rk,
        "cluster": cluster,
        "transactions": 10.0,
        "categories": 4.0,
        "merchants": 6.0,
        "active_days": 7.0,
        "mcc_codes": 4.0,
        "avg_transactions_per_day": 1.4,
        "category_diversity": 0.3,
        "active_day_ratio": 0.5,
        "day_activity_ratio": 0.4,
        "weekend_activity_ratio": 0.25,
        "evening_activity_ratio": 0.3,
        "night_activity_ratio": 0.05,
        "hourly_entropy": 0.4,
        "peak_hour": 18.0,
        "peak_hour_share": 0.2,
        "lifestyle_home_family": 0.2,
        "lifestyle_entertainment": 0.2,
        "lifestyle_active": 0.2,
        "lifestyle_self_care": 0.1,
        "lifestyle_tech": 0.1,
        "lifestyle_travel": 0.0,
        "lifestyle_sport": 0.0,
        "routine_score": 0.3,
        "social_score": 0.2,
        "homebody_score": 0.2,
        "commuter_score": 0.1,
        "nightlife_score": 0.05,
        "exploration_score": 0.1,
        "supermarkets_share": supermarkets,
        "fast_food_share": fast_food,
        "transport_share": 0.1,
        "fuel_share": 0.0,
        "restaurants_share": 0.1,
        "pharmacies_share": 0.0,
        "entertainment_share": 0.0,
    }


def test_online_feedback_boosts_liked_categories_and_penalizes_disliked(tmp_path):
    ranker = DatingRanker()
    ranker.user_features = pd.DataFrame([
        _row("user_1", 1, fast_food=0.2, supermarkets=0.2),
        _row("liked_profile", 1, fast_food=0.8, supermarkets=0.1),
        _row("disliked_profile", 1, fast_food=0.1, supermarkets=0.8),
        _row("candidate_like", 1, fast_food=0.75, supermarkets=0.1),
        _row("candidate_dislike", 1, fast_food=0.1, supermarkets=0.75),
    ])
    ranker.party_to_idx = {party: idx for idx, party in enumerate(ranker.user_features["party_rk"])}
    ranker.idx_to_party = {idx: party for party, idx in ranker.party_to_idx.items()}
    ranker.is_loaded = True
    ranker.online_feedback = {}
    ranker.online_feedback_path = tmp_path / "online_feedback.joblib"

    ranker.record_feedback("user_1", "liked_profile", "like")
    ranker.record_feedback("user_1", "disliked_profile", "dislike")

    ranked = ranker.rank_candidates("user_1", ["candidate_dislike", "candidate_like"], top_k=2)

    assert ranked[0]["candidate_id"] == "candidate_like"
    assert ranked[0]["score_breakdown"]["online_feedback_adjustment"] > 0
    assert ranked[1]["score_breakdown"]["online_feedback_adjustment"] < ranked[0]["score_breakdown"]["online_feedback_adjustment"]
