import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

import api
from ml_service import MatchExplanation, Recommendation


class FakeBackendEventStore:
    def __init__(self, profiles, user_stats, pair_stats):
        self.user_profiles = profiles
        self.user_stats = user_stats
        self.pair_stats = pair_stats
        self.events_count = 0

    def get_profile(self, user_id: str):
        profile = dict(self.user_profiles.get(user_id, {"user_id": user_id}))
        profile["stats"] = self.user_stats.get(
            user_id,
            {
                "user_id": user_id,
                "impressions_sent": 0,
                "likes_sent": 0,
                "dislikes_sent": 0,
                "matches": 0,
                "chat_starts_sent": 0,
                "replies_sent": 0,
                "blocks_sent": 0,
                "reports_sent": 0,
                "like_rate": 0.0,
                "response_rate": 0.0,
                "popularity_score": 0.0,
                "freshness_score": 0.0,
                "last_active_at": None,
            },
        )
        return profile


class FakeMLService:
    def __init__(self):
        self.is_loaded = True
        self._clusters = {"user_1": 1, "user_2": 1, "user_3": 2, "broken_user": 1}

    def health_check(self):
        return {"status": "healthy", "users_count": 3, "clusters_count": 2}

    def get_user_cluster(self, user_id: str):
        return self._clusters.get(user_id)

    def get_recommendations(self, user_id: str, limit: int = 10):
        if user_id not in self._clusters:
            return []
        return [
            Recommendation(
                party_rk="fallback_1",
                cluster=1,
                similarity=0.81,
                match_score=0.79,
                explanation="Схожий уровень активности",
            ),
            Recommendation(
                party_rk="fallback_2",
                cluster=2,
                similarity=0.72,
                match_score=0.64,
                explanation="Похожий круг интересов",
            ),
        ][:limit]

    def explain_match(self, user_id: str, candidate_id: str):
        if user_id not in self._clusters or candidate_id not in self._clusters:
            return None
        return MatchExplanation(
            user_cluster=self._clusters[user_id],
            candidate_cluster=self._clusters[candidate_id],
            same_cluster=self._clusters[user_id] == self._clusters[candidate_id],
            match_score=0.88,
            explanation="У вас похожий образ жизни",
            compatibility_factors=["Похожий образ жизни"],
        )

    def get_all_clusters(self):
        return []

    def get_cluster_info(self, cluster_id: int):
        return None


class FakeRankingModel:
    def __init__(self):
        self.is_loaded = True
        self.model = object()
        self.feedback_calls = []
        self.backend_profiles = {}
        self.backend_user_stats = {}
        self.backend_pair_stats = {}
        self.backend_events_count = 0
        self.backend_event_store = FakeBackendEventStore(
            self.backend_profiles,
            self.backend_user_stats,
            self.backend_pair_stats,
        )

    def get_recommendations_with_ranking(self, user_id: str, limit: int = 50):
        if user_id == "broken_user":
            raise RuntimeError("ranking failed")
        if user_id == "missing_user":
            return []
        items = [
            {
                "candidate_id": "cand_1",
                "cluster": 1,
                "cosine_similarity": 0.91,
                "rank_score": 0.95,
                "explanation": "Похожий образ жизни",
                "interpretation_summary": "Сильные стороны совпадения: высокий мэтч по категориям и ритму.",
                "positive_factors": [
                    "высокое совпадение по категориям трат",
                    "схожий ритм дня и недели",
                ],
                "negative_factors": [
                    "заметно отличается ритм выходных",
                ],
                "matched_categories": [
                    "супермаркеты и повседневные покупки",
                    "рестораны и встречи вне дома",
                ],
                "matched_time_patterns": [
                    "общий ритм дня",
                    "схожая вечерняя активность",
                ],
                "matched_lifestyle_signals": [
                    "домашний и семейный паттерн",
                    "уровень рутинности",
                ],
                "caution_flags": [
                    "сильно различается поведение в выходные",
                ],
                "top_signal_components": [
                    "совпадение категорий трат",
                    "совпадение ритма времени",
                ],
                "confidence_score": 0.82,
                "confidence_level": "high",
                "score_breakdown": {
                    "category_similarity": 0.28,
                    "time_similarity": 0.19,
                    "online_feedback_adjustment": 0.04,
                },
            },
            {
                "candidate_id": "cand_2",
                "cluster": 2,
                "cosine_similarity": 0.78,
                "rank_score": 0.74,
                "explanation": "Схожий уровень активности",
                "interpretation_summary": "Совпадение выглядит сильным: похожий образ жизни.",
                "positive_factors": [
                    "попадание в один поведенческий сегмент",
                ],
                "negative_factors": [],
                "score_breakdown": {
                    "category_similarity": 0.18,
                    "time_similarity": 0.11,
                    "online_feedback_adjustment": 0.00,
                },
            },
        ]
        return items[:limit]

    def record_feedback(self, user_id: str, candidate_id: str, action: str):
        self.feedback_calls.append(
            {"user_id": user_id, "candidate_id": candidate_id, "action": action}
        )
        return {
            "user_id": user_id,
            "likes_count": 1 if action == "like" else 0,
            "dislikes_count": 1 if action == "dislike" else 0,
            "top_liked_categories": (
                [{"category": "fast_food_share", "score": 0.7}]
                if action == "like" else []
            ),
            "top_disliked_categories": (
                [{"category": "supermarkets_share", "score": 0.6}]
                if action == "dislike" else []
            ),
            "preference_delta": [{"category": "fast_food_share", "score": 0.7}],
            "updated_at": "2026-03-16T00:00:00+00:00",
        }

    def get_online_preference_summary(self, user_id: str):
        return {
            "user_id": user_id,
            "likes_count": 3,
            "dislikes_count": 1,
            "top_liked_categories": [{"category": "fast_food_share", "score": 1.4}],
            "top_disliked_categories": [{"category": "supermarkets_share", "score": 0.4}],
            "preference_delta": [{"category": "fast_food_share", "score": 1.0}],
            "updated_at": "2026-03-16T00:00:00+00:00",
        }

    def upsert_backend_profiles(self, profiles):
        updated = 0
        for profile in profiles:
            user_id = profile["user_id"]
            self.backend_profiles[user_id] = {
                **profile,
                "stats": self.get_backend_user_stats(user_id),
            }
            updated += 1
        return {"updated_profiles": updated}

    def get_backend_user_stats(self, user_id: str):
        return self.backend_user_stats.get(
            user_id,
            {
                "user_id": user_id,
                "impressions_sent": 0,
                "likes_sent": 0,
                "dislikes_sent": 0,
                "matches": 0,
                "chat_starts_sent": 0,
                "replies_sent": 0,
                "blocks_sent": 0,
                "reports_sent": 0,
                "like_rate": 0.0,
                "response_rate": 0.0,
                "popularity_score": 0.0,
                "freshness_score": 0.0,
                "last_active_at": None,
            },
        )

    def get_backend_pair_stats(self, user_id: str, candidate_id: str):
        return self.backend_pair_stats.get(
            (user_id, candidate_id),
            {
                "user_id": user_id,
                "candidate_id": candidate_id,
                "impressions": 0,
                "likes": 0,
                "dislikes": 0,
                "matches": 0,
                "chat_starts": 0,
                "replies": 0,
                "blocks": 0,
                "reports": 0,
                "candidate_liked_user": 0,
                "mutual_like": 0,
                "blocked_by_any_side": 0,
                "reported_by_any_side": 0,
                "last_event_type": None,
                "last_event_at": None,
            },
        )

    def record_interaction_event(self, event_type: str, user_id: str, candidate_id: str, occurred_at=None, metadata=None):
        self.backend_events_count += 1
        self.backend_event_store.events_count = self.backend_events_count
        pair_stats = dict(self.get_backend_pair_stats(user_id, candidate_id))
        user_stats = dict(self.get_backend_user_stats(user_id))

        if event_type == "impression":
            pair_stats["impressions"] += 1
            user_stats["impressions_sent"] += 1
        elif event_type == "like":
            pair_stats["likes"] += 1
            user_stats["likes_sent"] += 1
        elif event_type == "dislike":
            pair_stats["dislikes"] += 1
            user_stats["dislikes_sent"] += 1
        elif event_type == "match":
            pair_stats["matches"] += 1
            user_stats["matches"] += 1
        elif event_type == "chat_start":
            pair_stats["chat_starts"] += 1
            user_stats["chat_starts_sent"] += 1
        elif event_type == "reply":
            pair_stats["replies"] += 1
            user_stats["replies_sent"] += 1
        elif event_type == "block":
            pair_stats["blocks"] += 1
            pair_stats["blocked_by_any_side"] = 1
            user_stats["blocks_sent"] += 1
        elif event_type == "report":
            pair_stats["reports"] += 1
            pair_stats["reported_by_any_side"] = 1
            user_stats["reports_sent"] += 1

        pair_stats["last_event_type"] = event_type
        pair_stats["last_event_at"] = occurred_at
        user_stats["like_rate"] = user_stats["likes_sent"] / max(user_stats["impressions_sent"], 1)
        self.backend_pair_stats[(user_id, candidate_id)] = pair_stats
        self.backend_user_stats[user_id] = user_stats

        preference_summary = None
        if event_type in {"like", "dislike"}:
            preference_summary = self.record_feedback(user_id, candidate_id, event_type)

        return {
            "event": {
                "event_id": self.backend_events_count,
                "event_type": event_type,
                "user_id": user_id,
                "candidate_id": candidate_id,
            },
            "user_stats": user_stats,
            "pair_stats": pair_stats,
            "preference_summary": preference_summary,
        }


class FakeTrainableRanker(FakeRankingModel):
    FEATURE_COLUMNS = ["same_cluster"]

    def __init__(self):
        super().__init__()
        self.user_features = pd.DataFrame({"party_rk": ["user_1", "user_2"]})
        self.saved_path = None
        self.generated_samples = None

    def load_data(self, *args, **kwargs):
        self.is_loaded = True

    def load(self, *args, **kwargs):
        self.model = object()

    def generate_training_data(self, n_samples: int = 10000):
        self.generated_samples = n_samples
        X = pd.DataFrame({"same_cluster": [1.0, 0.0, 1.0]})
        y = pd.Series([3.0, 1.0, 2.0]).to_numpy()
        qids = ["user_1", "user_1", "user_2"]
        return X, y, qids

    def train(self, X, y, qids):
        self.model = {"trained": True, "rows": len(X)}
        return self.model

    def save(self, path: str = "models/ranking_model.joblib"):
        self.saved_path = path


@pytest.fixture
def client(monkeypatch):
    original_startup = list(api.app.router.on_startup)
    api.app.router.on_startup = []

    monkeypatch.setattr(api, "ml_service", FakeMLService())
    monkeypatch.setattr(api, "ranking_model", FakeRankingModel())

    with TestClient(api.app) as test_client:
        yield test_client

    api.app.router.on_startup = original_startup


def test_get_ranked_candidate_ids(client):
    response = client.get("/recommendations/user_1/ids?limit=2")

    assert response.status_code == 200
    payload = response.json()
    assert payload["user_id"] == "user_1"
    assert payload["candidate_ids"] == ["cand_1", "cand_2"]
    assert payload["used_ranking"] is True
    assert payload["total"] == 2


def test_get_ranked_candidate_ids_falls_back_when_ranker_breaks(client):
    response = client.get("/recommendations/broken_user/ids?limit=2")

    assert response.status_code == 200
    payload = response.json()
    assert payload["candidate_ids"] == ["fallback_1", "fallback_2"]
    assert payload["used_ranking"] is False


def test_get_recommendations_returns_detailed_interpretability(client):
    response = client.get("/recommendations/user_1?limit=2")

    assert response.status_code == 200
    payload = response.json()
    first_item = payload["recommendations"][0]
    assert first_item["party_rk"] == "cand_1"
    assert "interpretation_summary" in first_item
    assert first_item["positive_factors"][0] == "высокое совпадение по категориям трат"
    assert first_item["negative_factors"][0] == "заметно отличается ритм выходных"
    assert first_item["matched_categories"][0] == "супермаркеты и повседневные покупки"
    assert first_item["matched_time_patterns"][0] == "общий ритм дня"
    assert first_item["matched_lifestyle_signals"][0] == "домашний и семейный паттерн"
    assert first_item["top_signal_components"][0] == "совпадение категорий трат"
    assert first_item["confidence_level"] == "high"
    assert first_item["confidence_score"] == 0.82
    assert first_item["score_breakdown"]["category_similarity"] == 0.28


def test_batch_ranked_candidate_ids_returns_partial_errors(client):
    response = client.post(
        "/recommendations/ids/batch",
        json={
            "user_ids": ["user_1", "missing_user"],
            "limit": 2,
            "use_ranking": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_users"] == 2
    assert payload["results"][0]["candidate_ids"] == ["cand_1", "cand_2"]
    assert payload["results"][1]["candidate_ids"] == []
    assert payload["results"][1]["error"] is not None


def test_service_status(client):
    response = client.get("/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["ml_service_loaded"] is True
    assert payload["ranking_loaded"] is True
    assert payload["ranking_trained"] is True
    assert payload["users_count"] == 3
    assert payload["backend_profiles_count"] == 0
    assert payload["backend_events_count"] == 0


def test_backend_profiles_and_stats_endpoints(client):
    upsert_response = client.post(
        "/backend/profiles",
        json={
            "profiles": [
                {
                    "user_id": "user_1",
                    "age": 28,
                    "city": "Samara",
                    "interests": ["travel", "coffee"],
                }
            ]
        },
    )

    assert upsert_response.status_code == 200
    assert upsert_response.json()["updated_profiles"] == 1

    profile_response = client.get("/backend/profiles/user_1")
    stats_response = client.get("/backend/stats/user_1")

    assert profile_response.status_code == 200
    assert profile_response.json()["profile"]["user_id"] == "user_1"
    assert stats_response.status_code == 200
    assert stats_response.json()["stats"]["user_id"] == "user_1"


def test_backend_event_and_pair_stats_endpoints(client):
    impression_response = client.post(
        "/backend/events/impression",
        json={"user_id": "user_1", "candidate_id": "cand_1"},
    )
    swipe_response = client.post(
        "/backend/events/swipe",
        json={"user_id": "user_1", "candidate_id": "cand_1", "action": "like"},
    )
    match_response = client.post(
        "/backend/events/match",
        json={"user_id": "user_1", "candidate_id": "cand_1"},
    )
    pair_response = client.get("/backend/pairs/user_1/cand_1")

    assert impression_response.status_code == 200
    assert swipe_response.status_code == 200
    assert swipe_response.json()["preference_summary"]["likes_count"] == 1
    assert match_response.status_code == 200
    assert pair_response.status_code == 200
    assert pair_response.json()["stats"]["impressions"] == 1
    assert pair_response.json()["stats"]["likes"] == 1
    assert pair_response.json()["stats"]["matches"] == 1


def test_backend_batch_events_endpoint(client):
    response = client.post(
        "/backend/events/batch",
        json={
            "events": [
                {"event_type": "impression", "user_id": "user_1", "candidate_id": "cand_1"},
                {"event_type": "like", "user_id": "user_1", "candidate_id": "cand_1"},
                {"event_type": "chat_start", "user_id": "user_1", "candidate_id": "cand_1"},
            ]
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "recorded"
    assert payload["processed_events"] == 3
    assert payload["total_events"] == 3


def test_record_feedback_endpoint(client):
    response = client.post(
        "/feedback/interactions",
        json={
            "user_id": "user_1",
            "candidate_id": "cand_1",
            "action": "like",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "recorded"
    assert payload["user_id"] == "user_1"
    assert payload["candidate_id"] == "cand_1"
    assert payload["action"] == "like"
    assert payload["likes_count"] == 1
    assert payload["top_liked_categories"][0]["category"] == "fast_food_share"


def test_get_user_preferences_endpoint(client):
    response = client.get("/feedback/user_1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["user_id"] == "user_1"
    assert payload["likes_count"] == 3
    assert payload["dislikes_count"] == 1
    assert payload["top_liked_categories"][0]["category"] == "fast_food_share"


def test_reload_models_endpoint(client, monkeypatch):
    reloaded_ml = FakeMLService()
    reloaded_ranker = FakeRankingModel()

    monkeypatch.setattr(api, "init_ml_service", lambda: reloaded_ml)
    monkeypatch.setattr(api, "_build_ranking_model", lambda: reloaded_ranker)

    response = client.post("/admin/models/reload")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["ml_service_loaded"] is True
    assert payload["ranking_loaded"] is True
    assert api.ml_service is reloaded_ml
    assert api.ranking_model is reloaded_ranker


def test_retrain_ranking_model_endpoint(client, monkeypatch):
    trained_instances = []

    def fake_ranker_factory():
        instance = FakeTrainableRanker()
        trained_instances.append(instance)
        return instance

    monkeypatch.setattr(api, "DatingRanker", fake_ranker_factory)

    response = client.post(
        "/admin/ranking/retrain",
        json={
            "n_samples": 1234,
            "model_path": "models/test_ranking_model.joblib",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "retrained"
    assert payload["n_samples"] == 1234
    assert payload["trained_pairs"] == 3
    assert payload["model_path"] == "models/test_ranking_model.joblib"
    assert payload["ranking_loaded"] is True
    assert payload["ranking_trained"] is True
    assert trained_instances[0].saved_path == "models/test_ranking_model.joblib"
    assert api.ranking_model is trained_instances[0]
