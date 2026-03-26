import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))

import ml_service


def test_ml_service_rebuilds_cluster_profiles_when_cluster_artifact_is_incompatible(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir()
    models_dir.mkdir()

    user_features = pd.DataFrame(
        [
            {
                "party_rk": "u1",
                "transactions": 10.0,
                "categories": 4.0,
                "merchants": 6.0,
                "active_days": 5.0,
                "mcc_codes": 4.0,
                "avg_transactions_per_day": 2.0,
                "category_diversity": 0.30,
            },
            {
                "party_rk": "u2",
                "transactions": 12.0,
                "categories": 5.0,
                "merchants": 7.0,
                "active_days": 6.0,
                "mcc_codes": 5.0,
                "avg_transactions_per_day": 2.1,
                "category_diversity": 0.35,
            },
        ]
    )
    user_features.to_csv(data_dir / "user_features.csv", index=False)
    pd.DataFrame({"party_rk": ["u1", "u2"], "cluster": [0, 0]}).to_csv(
        data_dir / "user_clusters.csv",
        index=False,
    )

    feature_cols = [
        "transactions",
        "categories",
        "merchants",
        "active_days",
        "mcc_codes",
        "avg_transactions_per_day",
        "category_diversity",
    ]
    X = user_features[feature_cols].to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(X)
    nn_model = NearestNeighbors(n_neighbors=2, metric="cosine", algorithm="brute")
    nn_model.fit(scaler.transform(X))

    joblib.dump(
        {
            "party_to_idx": {"u1": 0, "u2": 1},
            "idx_to_party": {0: "u1", 1: "u2"},
            "nn_model": nn_model,
            "feature_scaler": scaler,
            "feature_cols": feature_cols,
        },
        models_dir / "recommender.joblib",
    )
    joblib.dump({"cluster_profiles": {"format": "records", "records": []}}, models_dir / "cluster_model.joblib")

    original_joblib_load = ml_service.joblib.load

    def fake_joblib_load(path, *args, **kwargs):
        if str(path).endswith("cluster_model.joblib"):
            raise NotImplementedError("broken cluster profile payload")
        return original_joblib_load(path, *args, **kwargs)

    monkeypatch.setattr(ml_service.joblib, "load", fake_joblib_load)

    service = ml_service.MLService(models_dir=str(models_dir), data_dir=str(data_dir))

    assert service.load() is True
    assert service.is_loaded is True
    assert service.cluster_profiles is not None
    assert 0 in service.cluster_profiles.index

    cluster_info = service.get_cluster_info(0)
    assert cluster_info is not None
    assert cluster_info.size == 2
