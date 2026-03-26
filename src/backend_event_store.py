"""
Хранилище backend-событий дейтинг-сервиса.

Хранит:
- профили пользователей, пришедшие с backend
- append-only журнал interaction events
- агрегированные user stats и pair stats для online ranking/retraining
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import joblib


class BackendEventStore:
    """Локальное file-based хранилище interaction events и профилей."""

    USER_STAT_KEYS = (
        "impressions_sent",
        "impressions_received",
        "likes_sent",
        "likes_received",
        "dislikes_sent",
        "dislikes_received",
        "matches",
        "chat_starts_sent",
        "chat_starts_received",
        "replies_sent",
        "replies_received",
        "blocks_sent",
        "blocks_received",
        "reports_sent",
        "reports_received",
    )

    PAIR_STAT_KEYS = (
        "impressions",
        "likes",
        "dislikes",
        "matches",
        "chat_starts",
        "replies",
        "blocks",
        "reports",
    )

    def __init__(
        self,
        state_path: str = "data/backend_event_state.joblib",
        events_path: str = "data/backend_events.jsonl",
    ) -> None:
        self.state_path = Path(state_path)
        self.events_path = Path(events_path)
        self.user_profiles: Dict[str, Dict[str, Any]] = {}
        self.user_stats: Dict[str, Dict[str, Any]] = {}
        self.pair_stats: Dict[str, Dict[str, Any]] = {}
        self.events_count: int = 0
        self.is_loaded = False

    def load(self) -> None:
        """Загружает сохраненное состояние, если оно существует."""
        if self.state_path.exists():
            state = joblib.load(self.state_path)
            self.user_profiles = state.get("user_profiles", {})
            self.user_stats = state.get("user_stats", {})
            self.pair_stats = state.get("pair_stats", {})
            self.events_count = int(state.get("events_count", 0))
        else:
            self.user_profiles = {}
            self.user_stats = {}
            self.pair_stats = {}
            self.events_count = 0
        self.is_loaded = True

    def save(self) -> None:
        """Сохраняет агрегированное состояние."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "user_profiles": self.user_profiles,
                "user_stats": self.user_stats,
                "pair_stats": self.pair_stats,
                "events_count": self.events_count,
            },
            self.state_path,
        )

    def _ensure_loaded(self) -> None:
        if not self.is_loaded:
            self.load()

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _normalize_timestamp(self, occurred_at: Optional[str]) -> str:
        if not occurred_at:
            return self._now_iso()
        normalized = occurred_at.replace("Z", "+00:00")
        return datetime.fromisoformat(normalized).astimezone(timezone.utc).isoformat()

    def _pair_key(self, user_id: str, candidate_id: str) -> str:
        return f"{user_id}\t{candidate_id}"

    def _empty_user_stats(self) -> Dict[str, Any]:
        stats = {key: 0 for key in self.USER_STAT_KEYS}
        stats["last_active_at"] = None
        return stats

    def _empty_pair_stats(self) -> Dict[str, Any]:
        stats = {key: 0 for key in self.PAIR_STAT_KEYS}
        stats["last_event_type"] = None
        stats["last_event_at"] = None
        return stats

    def _get_user_stats_mut(self, user_id: str) -> Dict[str, Any]:
        if user_id not in self.user_stats:
            self.user_stats[user_id] = self._empty_user_stats()
        return self.user_stats[user_id]

    def _get_pair_stats_mut(self, user_id: str, candidate_id: str) -> Dict[str, Any]:
        key = self._pair_key(user_id, candidate_id)
        if key not in self.pair_stats:
            self.pair_stats[key] = self._empty_pair_stats()
        return self.pair_stats[key]

    def _append_event(self, record: Dict[str, Any]) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    def upsert_profiles(self, profiles: Iterable[Dict[str, Any]]) -> Dict[str, int]:
        """Upsert backend-профилей пользователей."""
        self._ensure_loaded()
        updated = 0

        for profile in profiles:
            user_id = str(profile["user_id"])
            normalized = dict(profile)
            normalized["user_id"] = user_id
            if normalized.get("last_active_at"):
                normalized["last_active_at"] = self._normalize_timestamp(normalized["last_active_at"])

            self.user_profiles[user_id] = {
                **self.user_profiles.get(user_id, {}),
                **normalized,
            }

            user_stats = self._get_user_stats_mut(user_id)
            if normalized.get("last_active_at"):
                user_stats["last_active_at"] = normalized["last_active_at"]
            updated += 1

        self.save()
        return {"updated_profiles": updated}

    def get_profile(self, user_id: str) -> Dict[str, Any]:
        """Возвращает профиль пользователя и его агрегаты."""
        self._ensure_loaded()
        profile = dict(self.user_profiles.get(user_id, {"user_id": user_id}))
        profile["stats"] = self.get_user_stats(user_id)
        return profile

    def _update_user_counters(self, event_type: str, user_id: str, candidate_id: str, ts: str) -> None:
        user_stats = self._get_user_stats_mut(user_id)
        candidate_stats = self._get_user_stats_mut(candidate_id)
        user_stats["last_active_at"] = ts

        if event_type == "impression":
            user_stats["impressions_sent"] += 1
            candidate_stats["impressions_received"] += 1
        elif event_type == "like":
            user_stats["likes_sent"] += 1
            candidate_stats["likes_received"] += 1
        elif event_type == "dislike":
            user_stats["dislikes_sent"] += 1
            candidate_stats["dislikes_received"] += 1
        elif event_type == "match":
            user_stats["matches"] += 1
            candidate_stats["matches"] += 1
        elif event_type == "chat_start":
            user_stats["chat_starts_sent"] += 1
            candidate_stats["chat_starts_received"] += 1
        elif event_type == "reply":
            user_stats["replies_sent"] += 1
            candidate_stats["replies_received"] += 1
        elif event_type == "block":
            user_stats["blocks_sent"] += 1
            candidate_stats["blocks_received"] += 1
        elif event_type == "report":
            user_stats["reports_sent"] += 1
            candidate_stats["reports_received"] += 1

    def _update_pair_counters(self, event_type: str, user_id: str, candidate_id: str, ts: str) -> None:
        pair_stats = self._get_pair_stats_mut(user_id, candidate_id)
        counter_map = {
            "impression": "impressions",
            "like": "likes",
            "dislike": "dislikes",
            "match": "matches",
            "chat_start": "chat_starts",
            "reply": "replies",
            "block": "blocks",
            "report": "reports",
        }
        pair_stats[counter_map[event_type]] += 1
        pair_stats["last_event_type"] = event_type
        pair_stats["last_event_at"] = ts

        if event_type == "match":
            reverse_pair = self._get_pair_stats_mut(candidate_id, user_id)
            reverse_pair["matches"] += 1
            reverse_pair["last_event_type"] = event_type
            reverse_pair["last_event_at"] = ts

    def record_event(
        self,
        event_type: str,
        user_id: str,
        candidate_id: str,
        occurred_at: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Записывает interaction event и обновляет агрегаты."""
        self._ensure_loaded()
        event_type = str(event_type)
        if event_type not in {"impression", "like", "dislike", "match", "chat_start", "reply", "block", "report"}:
            raise ValueError(f"Unsupported event_type: {event_type}")

        ts = self._normalize_timestamp(occurred_at)
        record = {
            "event_id": self.events_count + 1,
            "event_type": event_type,
            "user_id": str(user_id),
            "candidate_id": str(candidate_id),
            "occurred_at": ts,
            "metadata": metadata or {},
        }

        self._append_event(record)
        self.events_count += 1
        self._update_user_counters(event_type, record["user_id"], record["candidate_id"], ts)
        self._update_pair_counters(event_type, record["user_id"], record["candidate_id"], ts)
        self.save()
        return record

    def _compute_like_rate(self, stats: Dict[str, Any]) -> float:
        impressions = max(int(stats.get("impressions_sent", 0)), 1)
        return float(stats.get("likes_sent", 0) / impressions)

    def _compute_response_rate(self, stats: Dict[str, Any]) -> float:
        opportunities = max(
            int(stats.get("chat_starts_received", 0)) + int(stats.get("matches", 0)),
            1,
        )
        return float(stats.get("replies_sent", 0) / opportunities)

    def _compute_popularity_score(self, stats: Dict[str, Any]) -> float:
        impressions = max(int(stats.get("impressions_received", 0)), 1)
        return float(stats.get("likes_received", 0) / impressions)

    def _compute_freshness_score(self, stats: Dict[str, Any], profile: Optional[Dict[str, Any]] = None) -> float:
        last_active_at = stats.get("last_active_at")
        if not last_active_at and profile:
            last_active_at = profile.get("last_active_at")
        if not last_active_at:
            return 0.0

        dt = datetime.fromisoformat(str(last_active_at).replace("Z", "+00:00")).astimezone(timezone.utc)
        hours_since_active = max((datetime.now(timezone.utc) - dt).total_seconds() / 3600.0, 0.0)
        return float(max(0.0, 1.0 - min(hours_since_active / 168.0, 1.0)))

    def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """Возвращает агрегированные user stats и производные метрики."""
        self._ensure_loaded()
        raw_stats = dict(self.user_stats.get(user_id, self._empty_user_stats()))
        profile = self.user_profiles.get(user_id, {})

        derived = {
            "like_rate": self._compute_like_rate(raw_stats),
            "response_rate": self._compute_response_rate(raw_stats),
            "popularity_score": self._compute_popularity_score(raw_stats),
            "freshness_score": self._compute_freshness_score(raw_stats, profile),
        }

        return {
            "user_id": user_id,
            **raw_stats,
            **derived,
        }

    def get_pair_stats(self, user_id: str, candidate_id: str) -> Dict[str, Any]:
        """Возвращает directional + mutual статистику по паре."""
        self._ensure_loaded()
        direct = dict(self.pair_stats.get(self._pair_key(user_id, candidate_id), self._empty_pair_stats()))
        reverse = dict(self.pair_stats.get(self._pair_key(candidate_id, user_id), self._empty_pair_stats()))

        return {
            "user_id": user_id,
            "candidate_id": candidate_id,
            "impressions": int(direct.get("impressions", 0)),
            "likes": int(direct.get("likes", 0)),
            "dislikes": int(direct.get("dislikes", 0)),
            "matches": int(max(direct.get("matches", 0), reverse.get("matches", 0))),
            "chat_starts": int(direct.get("chat_starts", 0) + reverse.get("chat_starts", 0)),
            "replies": int(direct.get("replies", 0) + reverse.get("replies", 0)),
            "blocks": int(direct.get("blocks", 0)),
            "reports": int(direct.get("reports", 0)),
            "candidate_liked_user": int(reverse.get("likes", 0) > 0),
            "mutual_like": int(direct.get("likes", 0) > 0 and reverse.get("likes", 0) > 0),
            "blocked_by_any_side": int(direct.get("blocks", 0) > 0 or reverse.get("blocks", 0) > 0),
            "reported_by_any_side": int(direct.get("reports", 0) > 0 or reverse.get("reports", 0) > 0),
            "last_event_type": direct.get("last_event_type"),
            "last_event_at": direct.get("last_event_at"),
        }

    def get_pair_features(self, user_id: str, candidate_id: str) -> Dict[str, float]:
        """Возвращает pair/user features из interaction history."""
        user_stats = self.get_user_stats(user_id)
        candidate_stats = self.get_user_stats(candidate_id)
        pair_stats = self.get_pair_stats(user_id, candidate_id)

        return {
            "user_like_rate": float(user_stats["like_rate"]),
            "candidate_like_rate": float(candidate_stats["like_rate"]),
            "user_response_rate": float(user_stats["response_rate"]),
            "candidate_response_rate": float(candidate_stats["response_rate"]),
            "candidate_popularity_score": float(candidate_stats["popularity_score"]),
            "candidate_freshness_score": float(candidate_stats["freshness_score"]),
            "pair_impression_count": float(pair_stats["impressions"]),
            "pair_like_count": float(pair_stats["likes"]),
            "pair_dislike_count": float(pair_stats["dislikes"]),
            "pair_match_count": float(pair_stats["matches"]),
            "pair_chat_start_count": float(pair_stats["chat_starts"]),
            "pair_reply_count": float(pair_stats["replies"]),
            "candidate_liked_user": float(pair_stats["candidate_liked_user"]),
            "mutual_like": float(pair_stats["mutual_like"]),
            "blocked_by_any_side": float(pair_stats["blocked_by_any_side"]),
            "reported_by_any_side": float(pair_stats["reported_by_any_side"]),
        }

    def _compute_training_label(self, user_id: str, candidate_id: str) -> float:
        pair_stats = self.get_pair_stats(user_id, candidate_id)
        if pair_stats["reported_by_any_side"] or pair_stats["blocked_by_any_side"]:
            return 0.0
        if pair_stats["dislikes"] > 0 and pair_stats["likes"] == 0:
            return 0.0
        if pair_stats["replies"] > 0:
            return 5.0
        if pair_stats["chat_starts"] > 0:
            return 4.0
        if pair_stats["matches"] > 0:
            return 3.0
        if pair_stats["mutual_like"] > 0:
            return 2.0
        if pair_stats["likes"] > 0:
            return 1.0
        return 0.0

    def get_training_examples(self, limit: int = 100000) -> List[Dict[str, Any]]:
        """Возвращает directional training examples из interaction history."""
        self._ensure_loaded()
        examples: List[Dict[str, Any]] = []

        for key, pair_stats in self.pair_stats.items():
            if len(examples) >= limit:
                break
            user_id, candidate_id = key.split("\t", 1)
            has_signal = any(int(pair_stats.get(stat_key, 0)) > 0 for stat_key in self.PAIR_STAT_KEYS)
            if not has_signal:
                continue

            label = self._compute_training_label(user_id, candidate_id)
            if label <= 0.0 and int(pair_stats.get("impressions", 0)) == 0:
                continue

            examples.append(
                {
                    "user_id": user_id,
                    "candidate_id": candidate_id,
                    "label": label,
                }
            )

        return examples
