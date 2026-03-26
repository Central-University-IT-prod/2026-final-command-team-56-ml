from pathlib import Path

from backend_event_store import BackendEventStore


def test_backend_event_store_builds_pair_stats_and_training_labels(tmp_path: Path):
    store = BackendEventStore(
        state_path=str(tmp_path / "backend_event_state.joblib"),
        events_path=str(tmp_path / "backend_events.jsonl"),
    )
    store.load()

    store.record_event("impression", "user_a", "user_b")
    store.record_event("like", "user_a", "user_b")
    store.record_event("like", "user_b", "user_a")
    store.record_event("match", "user_a", "user_b")
    store.record_event("chat_start", "user_a", "user_b")
    store.record_event("reply", "user_b", "user_a")

    pair_stats = store.get_pair_stats("user_a", "user_b")
    assert pair_stats["impressions"] == 1
    assert pair_stats["likes"] == 1
    assert pair_stats["mutual_like"] == 1
    assert pair_stats["matches"] == 1
    assert pair_stats["chat_starts"] == 1
    assert pair_stats["replies"] == 1

    examples = store.get_training_examples(limit=10)
    example = next(item for item in examples if item["user_id"] == "user_a" and item["candidate_id"] == "user_b")
    assert example["label"] == 5.0


def test_backend_event_store_profiles_are_upserted(tmp_path: Path):
    store = BackendEventStore(
        state_path=str(tmp_path / "backend_event_state.joblib"),
        events_path=str(tmp_path / "backend_events.jsonl"),
    )
    store.load()

    result = store.upsert_profiles(
        [
            {
                "user_id": "user_x",
                "age": 29,
                "city": "Samara",
                "last_active_at": "2026-03-17T10:00:00+00:00",
            }
        ]
    )

    profile = store.get_profile("user_x")
    assert result["updated_profiles"] == 1
    assert profile["user_id"] == "user_x"
    assert profile["city"] == "Samara"
    assert profile["stats"]["last_active_at"] == "2026-03-17T10:00:00+00:00"
