"""
ML-модель кластеризации пользователей для дейтинг-сервиса.
Использует поведенческие паттерны из транзакционных данных.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

from mlflow_tracking import log_artifacts, log_metrics, log_params, start_mlflow_run
from runtime_limits import (
    DEFAULT_OFFLINE_SAMPLE_SIZE,
    apply_runtime_defaults,
    ensure_float32,
    optimize_dataframe_memory,
    read_feature_csv_optimized,
    resolve_sample_size,
)


class UserClusterModel:
    """Модель кластеризации пользователей."""
    
    def __init__(self, n_clusters: int = 8):
        self.n_clusters = n_clusters
        self.model = None
        self.feature_names = []
        self.cluster_profiles = None
        self.pca = PCA(n_components=2)

    @staticmethod
    def _serialize_cluster_profiles(cluster_profiles: pd.DataFrame | None) -> dict | None:
        """Сохраняет cluster_profiles в переносимом dict-формате вместо pickled DataFrame."""
        if cluster_profiles is None:
            return None
        normalized = cluster_profiles.reset_index().rename(columns={"index": "cluster"})
        records = normalized.to_dict(orient="records")
        return {
            "format": "records",
            "records": records,
        }

    @staticmethod
    def _deserialize_cluster_profiles(payload: object) -> pd.DataFrame | None:
        """Восстанавливает cluster_profiles из старого или нового формата."""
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
        
    def fit(self, X: np.ndarray, feature_names: list = None) -> dict:
        """
        Обучает модель кластеризации.
        
        Args:
            X: Матрица признаков (n_samples, n_features)
            feature_names: Названия признаков
            
        Returns:
            Метрики качества кластеризации
        """
        print(f"Обучение кластеризации на {X.shape[0]:,} пользователей...")
        print(f"Количество признаков: {X.shape[1]}")
        
        # Используем MiniBatchKMeans для больших данных
        self.model = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            batch_size=10000,
            n_init=10,
            max_iter=300
        )
        
        self.labels = self.model.fit_predict(X)
        self.feature_names = feature_names or [f'f{i}' for i in range(X.shape[1])]
        
        # Метрики качества
        metrics = {
            'silhouette': silhouette_score(X, self.labels, sample_size=min(50000, len(X))),
            'davies_bouldin': davies_bouldin_score(X, self.labels),
            'inertia': self.model.inertia_
        }
        
        print(f"\nМетрики качества:")
        print(f"  Silhouette Score: {metrics['silhouette']:.4f}")
        print(f"  Davies-Bouldin: {metrics['davies_bouldin']:.4f}")
        print(f"  Inertia: {metrics['inertia']:.2f}")
        
        return metrics
    
    def find_optimal_clusters(self, X: np.ndarray, max_k: int = 12) -> dict:
        """Находит оптимальное количество кластеров."""
        print("Поиск оптимального количества кластеров...")
        
        results = []
        for k in range(3, max_k + 1):
            print(f"  k={k}...", end=" ")
            model = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=10000)
            labels = model.fit_predict(X)
            
            sil = silhouette_score(X, labels, sample_size=min(50000, len(X)))
            db = davies_bouldin_score(X, labels)
            
            results.append({'k': k, 'silhouette': sil, 'davies_bouldin': db, 'inertia': model.inertia_})
            print(f"sil={sil:.4f}, db={db:.4f}")
        
        results_df = pd.DataFrame(results)
        
        # Выбираем оптимальное k (максимальный silhouette)
        optimal_k = results_df.loc[results_df['silhouette'].idxmax(), 'k']
        print(f"\nОптимальное k: {int(optimal_k)}")
        
        return results_df
    
    def analyze_clusters(self, user_features: pd.DataFrame, X: np.ndarray) -> pd.DataFrame:
        """Анализирует профили кластеров."""
        user_features = user_features.copy()
        user_features['cluster'] = self.labels
        
        # Профили кластеров
        self.cluster_profiles = user_features.groupby('cluster').agg({
            'party_rk': 'count',
        }).rename(columns={'party_rk': 'size'})
        
        # Добавляем средние значения признаков
        numeric_cols = user_features.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'cluster':
                self.cluster_profiles[f'{col}_mean'] = user_features.groupby('cluster')[col].mean()
        
        print("\nПрофили кластеров:")
        print(self.cluster_profiles)
        
        return self.cluster_profiles
    
    def visualize_clusters(self, X: np.ndarray, save_path: str = "models/cluster_viz.png"):
        """Визуализирует кластеры с помощью PCA."""
        print("Визуализация кластеров...")
        
        # PCA для 2D визуализации
        X_pca = self.pca.fit_transform(X[:min(50000, len(X))])
        labels_sample = self.labels[:min(50000, len(X))]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot
        scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_sample, 
                                   cmap='viridis', alpha=0.5, s=1)
        axes[0].set_xlabel(f'PC1 ({self.pca.explained_variance_ratio_[0]:.2%})')
        axes[0].set_ylabel(f'PC2 ({self.pca.explained_variance_ratio_[1]:.2%})')
        axes[0].set_title('Кластеры пользователей (PCA)')
        plt.colorbar(scatter, ax=axes[0], label='Cluster')
        
        # Размер кластеров
        cluster_sizes = pd.Series(self.labels).value_counts().sort_index()
        axes[1].bar(range(len(cluster_sizes)), cluster_sizes.values)
        axes[1].set_xlabel('Cluster')
        axes[1].set_ylabel('Количество пользователей')
        axes[1].set_title('Размер кластеров')
        
        plt.tight_layout()
        Path(save_path).parent.mkdir(exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Визуализация сохранена в {save_path}")
        plt.close()
    
    def save(self, path: str = "models/cluster_model.joblib"):
        """Сохраняет модель."""
        Path(path).parent.mkdir(exist_ok=True)
        joblib.dump({
            'model': self.model,
            'n_clusters': self.n_clusters,
            'feature_names': self.feature_names,
            'cluster_profiles': self._serialize_cluster_profiles(self.cluster_profiles),
            'pca': self.pca,
        }, path)
        print(f"Модель сохранена в {path}")
    
    def load(self, path: str = "models/cluster_model.joblib"):
        """Загружает модель."""
        data = joblib.load(path)
        self.model = data['model']
        self.n_clusters = data['n_clusters']
        self.feature_names = data['feature_names']
        self.cluster_profiles = self._deserialize_cluster_profiles(data.get('cluster_profiles'))
        self.pca = data['pca']
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказывает кластер для новых данных."""
        return self.model.predict(X)
    
    def get_cluster_description(self, cluster_id: int) -> dict:
        """Возвращает описание кластера."""
        if self.cluster_profiles is None:
            return {}
        
        profile = self.cluster_profiles.loc[cluster_id]
        return {
            'size': int(profile['size']),
            'size_pct': f"{profile['size'] / self.cluster_profiles['size'].sum() * 100:.1f}%",
        }


def run_clustering(sample_size: int | None = None):
    """Запускает полный пайплайн кластеризации."""
    apply_runtime_defaults(memory_limit_gb=12, threads=2)

    print("="*70)
    print("ML: КЛАСТЕРИЗАЦИЯ ПОЛЬЗОВАТЕЛЕЙ")
    print("="*70)

    # Используем доступные числовые признаки
    feature_cols = ['transactions', 'categories', 'merchants', 'active_days', 
                    'mcc_codes', 'avg_transactions_per_day', 'category_diversity']

    if sample_size is None:
        sample_size = resolve_sample_size(
            ("ML_CLUSTERING_SAMPLE_SIZE", "ML_OFFLINE_SAMPLE_SIZE"),
            default=DEFAULT_OFFLINE_SAMPLE_SIZE,
        )

    with start_mlflow_run("clustering-train", tags={"stage": "clustering"}) as mlflow_run:
        # Загружаем только нужные колонки, чтобы не раздувать память.
        print("\nЗагрузка признаков пользователей...")
        user_features = read_feature_csv_optimized(
            "data/user_features.csv",
            usecols=['party_rk', *feature_cols],
            sample_size=sample_size,
        )
        user_features = optimize_dataframe_memory(user_features)
        print(f"Загружено {len(user_features):,} пользователей")
        if sample_size is not None:
            print(f"Используется обучающая выборка до {sample_size:,} пользователей")

        print(f"\nПризнаки для кластеризации: {feature_cols}")

        # Подготавливаем данные для кластеризации
        print("\nПодготовка данных...")
        X = ensure_float32(user_features[feature_cols].fillna(0).values)

        # Нормализация
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = ensure_float32(scaler.fit_transform(X))

        # Обучаем модель с 8 кластерами
        print("\nОбучение модели кластеризации...")
        model = UserClusterModel(n_clusters=8)
        metrics = model.fit(X_scaled, feature_cols)

        # Анализируем кластеры
        cluster_profiles = model.analyze_clusters(user_features, X_scaled)

        # Визуализация
        model.visualize_clusters(X_scaled)

        # Сохраняем
        model.save()

        # Сохраняем метки кластеров
        user_features['cluster'] = model.labels
        user_features[['party_rk', 'cluster']].to_csv("data/user_clusters.csv", index=False)
        print(f"\nМетки кластеров сохранены в data/user_clusters.csv")

        log_params(mlflow_run, {
            "sample_size": sample_size,
            "users_count": len(user_features),
            "feature_count": len(feature_cols),
            "n_clusters": model.n_clusters,
        })
        log_metrics(mlflow_run, metrics)
        log_artifacts(mlflow_run, [
            "models/cluster_model.joblib",
            "models/cluster_viz.png",
            "data/user_clusters.csv",
        ])

        return model, user_features, metrics


if __name__ == "__main__":
    model, user_features, metrics = run_clustering()
