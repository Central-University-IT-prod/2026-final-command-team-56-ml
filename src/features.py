"""
Feature Engineering: создание признаков пользователей из транзакционных данных.
Использует инкрементальный подход для работы с большими данными.
"""

import glob
import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class UserFeatureExtractor:
    """Извлекает признаки пользователей из транзакционных данных."""
    
    # Группировка категорий по интересам для match-making
    LIFESTYLE_CATEGORIES = {
        'home_family': ['Супермаркеты', 'Дом/Ремонт', 'Аптеки', 'Медицинские услуги', 'Животные'],
        'entertainment': ['Развлечения', 'Рестораны', 'Фаст Фуд', 'Книги', 'Кино'],
        'active': ['Транспорт', 'Топливо', 'Автоуслуги', 'Аренда авто'],
        'self_care': ['Красота', 'Одежда/Обувь', 'Медицинские услуги'],
        'tech': ['Связь/Телеком', 'Финансовые услуги'],
        'travel': ['Ж/д билеты', 'Авиабилеты', 'Отели', 'Турагентства'],
        'sport': ['Спорттовары'],
    }

    CATEGORY_FEATURES = {
        'supermarkets': ['Супермаркеты'],
        'fast_food': ['Фаст Фуд'],
        'transport': ['Транспорт'],
        'fuel': ['Топливо'],
        'restaurants': ['Рестораны'],
        'pharmacies': ['Аптеки'],
        'entertainment': ['Развлечения'],
    }

    DAY_HOURS = tuple(range(8, 21))
    EVENING_HOURS = (18, 19, 20, 21, 22)
    NIGHT_HOURS = (0, 1, 2, 3, 4, 5)
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.scaler = StandardScaler()
        self.feature_names = []
        self.category_list = []
        self.merchant_feature_map: Dict[str, str] = {}
        self.all_categories = set()

    def load_final_stats(self) -> dict:
        """Загружает финальную статистику из EDA."""
        stats_path = self.data_dir / "final_stats.pkl"
        if stats_path.exists():
            with open(stats_path, 'rb') as f:
                return pickle.load(f)
        return None

    def _get_observation_days(self) -> int:
        """Возвращает длину доступного временного окна в днях."""
        stats = self.load_final_stats() or {}
        date_min = stats.get('date_min')
        date_max = stats.get('date_max')

        if date_min is None or date_max is None:
            return 30

        date_min = pd.to_datetime(date_min)
        date_max = pd.to_datetime(date_max)
        return max(int((date_max - date_min).days) + 1, 1)
    
    def get_all_categories(self) -> List[str]:
        """Получает список всех категорий из данных."""
        if self.category_list:
            return self.category_list

        report_path = self.data_dir / "final_eda_report.txt"
        if report_path.exists():
            categories: List[str] = []
            inside_category_block = False

            with open(report_path, 'r', encoding='utf-8') as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue

                    if line.startswith('КАТЕГОРИИ'):
                        inside_category_block = True
                        continue
                    if inside_category_block and line.startswith('МЕРЧАНТЫ'):
                        break
                    if not inside_category_block:
                        continue
                    if ':' not in line or '(' not in line:
                        continue

                    category = line.split(':', 1)[0].strip()
                    if category:
                        categories.append(category)

            if categories:
                self.category_list = categories

        # Если не нашли, загружаем из выборки
        if not self.category_list:
            sample_file = self.data_dir / "sample_data.csv"
            if sample_file.exists():
                df = pd.read_csv(sample_file, nrows=10000)
                self.category_list = sorted(df['category_nm'].dropna().unique())

        return self.category_list

    def _sanitize_feature_name(self, value: str, fallback: str) -> str:
        """Приводит произвольное имя категории/мерчанта к ASCII-like feature slug."""
        value = value.lower()
        value = re.sub(r'[^a-z0-9]+', '_', value)
        value = re.sub(r'_+', '_', value).strip('_')
        return value or fallback

    def get_top_merchants(self, limit: int = 15) -> Dict[str, str]:
        """Возвращает словарь {normalized_merchant_name: feature_slug} для top merchants."""
        if self.merchant_feature_map:
            return self.merchant_feature_map

        report_path = self.data_dir / "final_eda_report.txt"
        merchant_names: List[str] = []
        if report_path.exists():
            inside_merchant_block = False

            with open(report_path, 'r', encoding='utf-8') as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue

                    if line.startswith('МЕРЧАНТЫ'):
                        inside_merchant_block = True
                        continue
                    if inside_merchant_block and line.startswith('MCC'):
                        break
                    if not inside_merchant_block:
                        continue
                    if ':' not in line or '(' not in line:
                        continue

                    merchant_name = line.rsplit(':', 1)[0].strip()
                    if merchant_name:
                        merchant_names.append(merchant_name)
                    if len(merchant_names) >= limit:
                        break

        if not merchant_names:
            sample_file = self.data_dir / "sample_data.csv"
            if sample_file.exists():
                df = pd.read_csv(sample_file, nrows=50000)
                merchant_names = (
                    df['merchant_nm']
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .value_counts()
                    .head(limit)
                    .index
                    .tolist()
                )

        feature_map: Dict[str, str] = {}
        used_slugs = set()
        for idx, merchant_name in enumerate(merchant_names, start=1):
            normalized_name = merchant_name.upper().strip()
            slug = self._sanitize_feature_name(normalized_name, f'merchant_{idx:02d}')
            if slug in used_slugs:
                slug = f'{slug}_{idx:02d}'
            used_slugs.add(slug)
            feature_map[normalized_name] = slug

        self.merchant_feature_map = feature_map
        return self.merchant_feature_map

    def _read_transactions(self, file_path: str) -> pd.DataFrame:
        """Читает транзакции с оптимизированными типами."""
        return pd.read_csv(
            file_path,
            dtype={
                'party_rk': 'string',
                'transaction_rk': 'string',
                'merchant_type_code': 'Int32',
                'merchant_nm': 'string',
                'category_nm': 'string',
            },
            parse_dates=['real_transaction_dttm'],
        )

    def process_file_incremental(self, file_path: str) -> pd.DataFrame:
        """Обрабатывает один файл и возвращает агрегаты пользователей по файлу."""
        df = self._read_transactions(file_path)

        if df.empty:
            return pd.DataFrame(columns=['party_rk'])

        df['hour'] = df['real_transaction_dttm'].dt.hour.astype('int8')
        df['day_of_week'] = df['real_transaction_dttm'].dt.dayofweek.astype('int8')
        df['date'] = df['real_transaction_dttm'].dt.date
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype('int8')
        df['is_day'] = df['hour'].isin(self.DAY_HOURS).astype('int8')
        df['is_evening'] = df['hour'].isin(self.EVENING_HOURS).astype('int8')
        df['is_night'] = df['hour'].isin(self.NIGHT_HOURS).astype('int8')
        df['merchant_nm_normalized'] = df['merchant_nm'].fillna('').astype(str).str.upper().str.strip()

        grouped = df.groupby('party_rk').agg(
            transactions=('transaction_rk', 'count'),
            categories=('category_nm', 'nunique'),
            merchants=('merchant_nm', 'nunique'),
            active_days=('date', 'nunique'),
            mcc_codes=('merchant_type_code', 'nunique'),
            day_transactions=('is_day', 'sum'),
            weekend_transactions=('is_weekend', 'sum'),
            evening_transactions=('is_evening', 'sum'),
            night_transactions=('is_night', 'sum'),
        )

        for lifestyle_group, categories in self.LIFESTYLE_CATEGORIES.items():
            column = f'lifestyle_{lifestyle_group}_transactions'
            df[column] = df['category_nm'].isin(categories).astype('int8')
            grouped[column] = df.groupby('party_rk')[column].sum()

        for feature_name, categories in self.CATEGORY_FEATURES.items():
            column = f'{feature_name}_transactions'
            df[column] = df['category_nm'].isin(categories).astype('int8')
            grouped[column] = df.groupby('party_rk')[column].sum()

        for merchant_name, merchant_slug in self.get_top_merchants().items():
            column = f'merchant_{merchant_slug}_transactions'
            df[column] = (df['merchant_nm_normalized'] == merchant_name).astype('int8')
            grouped[column] = df.groupby('party_rk')[column].sum()

        hour_counts = (
            df.groupby(['party_rk', 'hour'])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=range(24), fill_value=0)
        )
        hour_counts.columns = [f'hour_{hour}_transactions' for hour in hour_counts.columns]

        grouped = grouped.join(hour_counts, how='left')
        grouped = grouped.reset_index()

        return grouped

    def _load_base_user_stats(self) -> Optional[pd.DataFrame]:
        """Загружает базовые агрегаты пользователей из EDA."""
        stats = self.load_final_stats()
        if not stats or 'final_user_stats' not in stats:
            return None

        user_stats = stats['final_user_stats'].reset_index()
        user_stats.columns = [
            'party_rk',
            'transactions',
            'categories',
            'merchants',
            'active_days',
            'mcc_codes',
        ]
        return user_stats

    def _aggregate_feature_frames(self, frames: List[pd.DataFrame]) -> pd.DataFrame:
        """Объединяет пачку user-level фреймов с корректными правилами агрегации."""
        if not frames:
            return pd.DataFrame(columns=['party_rk'])

        merged = pd.concat(frames, ignore_index=True)
        numeric_cols = [col for col in merged.columns if col != 'party_rk']

        max_cols = {'categories', 'merchants', 'mcc_codes'}
        agg_map = {
            col: ('max' if col in max_cols else 'sum')
            for col in numeric_cols
        }

        return merged.groupby('party_rk', as_index=False).agg(agg_map)

    def build_behavioral_features_from_raw(
        self,
        max_files: Optional[int] = None,
        batch_size: int = 10,
    ) -> pd.DataFrame:
        """Строит behavioral-фичи из raw transaction-файлов."""
        all_files = sorted(glob.glob(str(self.data_dir / "prod_data*" / "transaction_*.csv")))
        if max_files is not None:
            all_files = all_files[:max_files]

        if not all_files:
            return pd.DataFrame(columns=['party_rk'])

        batch_frames: List[pd.DataFrame] = []
        cumulative_frames: List[pd.DataFrame] = []

        for file_idx, file_path in enumerate(all_files, start=1):
            file_features = self.process_file_incremental(file_path)
            batch_frames.append(file_features)

            if len(batch_frames) >= batch_size:
                cumulative_frames.append(self._aggregate_feature_frames(batch_frames))
                batch_frames = []

                if len(cumulative_frames) >= 2:
                    cumulative_frames = [self._aggregate_feature_frames(cumulative_frames)]

            if file_idx % 25 == 0:
                print(f"  Обработано файлов: {file_idx}/{len(all_files)}")

        if batch_frames:
            cumulative_frames.append(self._aggregate_feature_frames(batch_frames))

        return self._aggregate_feature_frames(cumulative_frames)

    def _finalize_features(
        self,
        base_features: pd.DataFrame,
        behavioral_features: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Собирает финальный набор user-level фичей для ranking и serving."""
        if behavioral_features is not None and not behavioral_features.empty:
            behavior = behavioral_features.copy()
            duplicate_base_cols = ['transactions', 'categories', 'merchants', 'active_days', 'mcc_codes']
            behavior = behavior.drop(
                columns=[col for col in duplicate_base_cols if col in behavior.columns],
                errors='ignore',
            )
            features = base_features.merge(behavior, on='party_rk', how='left')
        else:
            features = base_features.copy()

        features['avg_transactions_per_day'] = (
            features['transactions'] / features['active_days'].clip(lower=1)
        )
        features['category_diversity'] = (
            features['categories'] / max(len(self.get_all_categories()), 1)
        )
        observation_days = self._get_observation_days()
        features['active_day_ratio'] = (
            features['active_days'] / max(observation_days, 1)
        )

        count_feature_pairs = {
            'day_activity_ratio': 'day_transactions',
            'weekend_activity_ratio': 'weekend_transactions',
            'evening_activity_ratio': 'evening_transactions',
            'night_activity_ratio': 'night_transactions',
            'lifestyle_home_family': 'lifestyle_home_family_transactions',
            'lifestyle_entertainment': 'lifestyle_entertainment_transactions',
            'lifestyle_active': 'lifestyle_active_transactions',
            'lifestyle_self_care': 'lifestyle_self_care_transactions',
            'lifestyle_tech': 'lifestyle_tech_transactions',
            'lifestyle_travel': 'lifestyle_travel_transactions',
            'lifestyle_sport': 'lifestyle_sport_transactions',
            'supermarkets_share': 'supermarkets_transactions',
            'fast_food_share': 'fast_food_transactions',
            'transport_share': 'transport_transactions',
            'fuel_share': 'fuel_transactions',
            'restaurants_share': 'restaurants_transactions',
            'pharmacies_share': 'pharmacies_transactions',
            'entertainment_share': 'entertainment_transactions',
        }

        for feature_name, source_col in count_feature_pairs.items():
            if source_col in features.columns:
                features[feature_name] = (
                    features[source_col] / features['transactions'].clip(lower=1)
                )
            else:
                features[feature_name] = 0.0

        merchant_transaction_cols = [
            col for col in features.columns
            if col.startswith('merchant_') and col.endswith('_transactions')
        ]
        for transaction_col in merchant_transaction_cols:
            share_col = transaction_col.replace('_transactions', '_share')
            features[share_col] = (
                features[transaction_col] / features['transactions'].clip(lower=1)
            )

        merchant_share_cols = [col for col in features.columns if col.startswith('merchant_') and col.endswith('_share')]
        if merchant_share_cols:
            merchant_share_matrix = features[merchant_share_cols].to_numpy()
            features['top1_merchant_share'] = merchant_share_matrix.max(axis=1)
            if merchant_share_matrix.shape[1] >= 3:
                features['top3_merchant_share'] = np.sort(merchant_share_matrix, axis=1)[:, -3:].sum(axis=1)
            else:
                features['top3_merchant_share'] = merchant_share_matrix.sum(axis=1)
        else:
            features['top1_merchant_share'] = 0.0
            features['top3_merchant_share'] = 0.0

        hour_cols = [f'hour_{hour}_transactions' for hour in range(24)]
        missing_hour_cols = [col for col in hour_cols if col not in features.columns]
        for col in missing_hour_cols:
            features[col] = 0

        peak_hour_matrix = features[hour_cols].to_numpy()
        features['peak_hour'] = np.argmax(peak_hour_matrix, axis=1).astype('int8')
        features['peak_hour_is_evening'] = features['peak_hour'].isin(self.EVENING_HOURS).astype('int8')
        features['peak_hour_share'] = (
            np.max(peak_hour_matrix, axis=1) / features['transactions'].clip(lower=1)
        )

        hourly_distribution = (
            peak_hour_matrix / features['transactions'].clip(lower=1).to_numpy().reshape(-1, 1)
        )
        hourly_distribution = np.clip(hourly_distribution, 1e-9, None)
        features['hourly_entropy'] = -np.sum(
            hourly_distribution * np.log(hourly_distribution),
            axis=1,
        ) / np.log(24)
        features['hourly_entropy'] = features['hourly_entropy'].clip(lower=0, upper=1)

        # Если enrichment не запускался, оставляем служебные счетчики нулевыми.
        missing_service_cols = [
            'day_transactions',
            'weekend_transactions',
            'evening_transactions',
            'night_transactions',
        ]
        for col in missing_service_cols:
            if col not in features.columns:
                features[col] = 0

        # Интерпретируемые lifestyle/rhythm scores для retrieval и ranking.
        features['routine_score'] = (
            0.40 * features['active_day_ratio']
            + 0.30 * features['peak_hour_share']
            + 0.30 * (1 - features['hourly_entropy'])
        ).clip(0, 1)
        features['social_score'] = (
            0.35 * features['restaurants_share']
            + 0.25 * features['entertainment_share']
            + 0.20 * features['evening_activity_ratio']
            + 0.20 * features['weekend_activity_ratio']
        ).clip(0, 1)
        features['homebody_score'] = (
            0.35 * features['lifestyle_home_family']
            + 0.25 * features['supermarkets_share']
            + 0.20 * features['weekend_activity_ratio']
            + 0.20 * (1 - features['transport_share'])
        ).clip(0, 1)
        features['commuter_score'] = (
            0.40 * features['transport_share']
            + 0.20 * features['day_activity_ratio']
            + 0.20 * (1 - features['weekend_activity_ratio'])
            + 0.20 * features['active_day_ratio']
        ).clip(0, 1)
        features['nightlife_score'] = (
            0.35 * features['night_activity_ratio']
            + 0.25 * features['evening_activity_ratio']
            + 0.20 * features['restaurants_share']
            + 0.20 * features['entertainment_share']
        ).clip(0, 1)
        features['exploration_score'] = (
            0.40 * features['category_diversity']
            + 0.30 * features['hourly_entropy']
            + 0.30 * (1 - features['routine_score'])
        ).clip(0, 1)

        return features

    def build_features_from_all_data(
        self,
        use_stats: bool = True,
        enrich_from_raw: bool = True,
        max_files: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Строит признаки по всем данным.
        Если use_stats=True, загружает базовые агрегаты из финальной статистики.
        Если enrich_from_raw=True, достраивает ranking-ready behavioral-фичи из raw файлов.
        """
        base_features = self._load_base_user_stats() if use_stats else None

        behavioral_features = None
        if enrich_from_raw:
            print("Обогащение behavioral-фичами из raw данных...")
            behavioral_features = self.build_behavioral_features_from_raw(max_files=max_files)
            print(f"Собрано behavioral-фичей для {len(behavioral_features):,} пользователей")

        if base_features is None:
            if behavioral_features is None or behavioral_features.empty:
                raise FileNotFoundError("Не найдены ни финальные агрегаты EDA, ни raw файлы транзакций")

            base_features = behavioral_features[['party_rk', 'transactions', 'categories', 'merchants', 'active_days', 'mcc_codes']].copy()

        user_features = self._finalize_features(base_features, behavioral_features)
        print(f"Загружено {len(user_features):,} пользователей")

        return user_features
    
    def prepare_for_clustering(self, user_features: pd.DataFrame) -> np.ndarray:
        """Подготавливает признаки для кластеризации."""
        # Выбираем признаки
        feature_cols = [
            'transactions',
            'categories',
            'merchants',
            'active_days',
            'mcc_codes',
            'avg_transactions_per_day',
            'category_diversity',
            'active_day_ratio',
            'top1_merchant_share',
            'top3_merchant_share',
            'day_activity_ratio',
            'weekend_activity_ratio',
            'evening_activity_ratio',
            'night_activity_ratio',
            'hourly_entropy',
            'peak_hour_share',
            'routine_score',
            'social_score',
            'homebody_score',
            'commuter_score',
            'nightlife_score',
            'exploration_score',
        ]

        # Добавляем lifestyle признаки
        lifestyle_cols = [c for c in user_features.columns if c.startswith('lifestyle_')]
        feature_cols += lifestyle_cols

        share_cols = [c for c in user_features.columns if c.endswith('_share')]
        feature_cols += share_cols

        self.feature_names = [c for c in feature_cols if c in user_features.columns]

        # Заполняем и нормализуем
        X = user_features[self.feature_names].fillna(0)
        X_scaled = self.scaler.fit_transform(X)

        return X_scaled
    
    def save(self, path: str = "models/feature_extractor.joblib") -> None:
        """Сохраняет экстрактор."""
        Path(path).parent.mkdir(exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'category_list': self.category_list,
            'merchant_feature_map': self.merchant_feature_map,
            'lifestyle_categories': self.LIFESTYLE_CATEGORIES,
        }, path)
    
    def load(self, path: str = "models/feature_extractor.joblib") -> None:
        """Загружает экстрактор."""
        data = joblib.load(path)
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.category_list = data['category_list']
        self.merchant_feature_map = data.get('merchant_feature_map', {})
        self.LIFESTYLE_CATEGORIES = data.get('lifestyle_categories', self.LIFESTYLE_CATEGORIES)


def run_feature_engineering():
    """Запускает feature engineering."""
    print("="*70)
    print("FEATURE ENGINEERING")
    print("="*70)

    extractor = UserFeatureExtractor("data")

    # Базовые агрегаты берем из EDA, ranking-ready behavioral фичи - из raw данных.
    user_features = extractor.build_features_from_all_data(
        use_stats=True,
        enrich_from_raw=True,
    )

    print(f"\nПризнаки пользователей: {user_features.shape}")
    print(f"\nПример:\n{user_features.head()}")

    # Сохраняем
    user_features.to_csv("data/user_features.csv", index=False)
    extractor.save()

    print("\nПризнаки сохранены в data/user_features.csv")

    return extractor, user_features


def update_features_incremental(new_file_path: str, existing_features_path: str = "data/user_features.csv") -> pd.DataFrame:
    """
    Обновляет признаки пользователей новыми данными.
    
    Args:
        new_file_path: Путь к новому файлу с транзакциями
        existing_features_path: Путь к существующим признакам
        
    Returns:
        Обновленные признаки
    """
    print(f"Инкрементальное обновление из {new_file_path}...")
    
    # Загружаем существующие признаки
    if Path(existing_features_path).exists():
        existing_features = pd.read_csv(existing_features_path)
        print(f"Загружено {len(existing_features):,} существующих пользователей")
    else:
        existing_features = pd.DataFrame()
        print("Существующие признаки не найдены, создаем новые")
    
    # Обрабатываем новый файл
    extractor = UserFeatureExtractor("data")
    new_features = extractor.process_file_incremental(new_file_path)
    print(f"Обработано {len(new_features):,} пользователей из нового файла")

    if len(existing_features) > 0:
        required_counter_cols = {
            'day_transactions',
            'weekend_transactions',
            'evening_transactions',
            'night_transactions',
            'lifestyle_home_family_transactions',
            'lifestyle_entertainment_transactions',
            'lifestyle_active_transactions',
            'lifestyle_self_care_transactions',
        }
        missing_cols = required_counter_cols - set(existing_features.columns)
        if missing_cols:
            raise ValueError(
                "Существующий user_features.csv не содержит сырые behavioral-счетчики. "
                "Сначала пересоберите признаки полным пайплайном src/features.py."
            )

        merged = extractor._aggregate_feature_frames([existing_features, new_features])
    else:
        merged = new_features

    base_cols = ['party_rk', 'transactions', 'categories', 'merchants', 'active_days', 'mcc_codes']
    base_features = merged[base_cols].copy()
    updated_features = extractor._finalize_features(base_features, merged)

    updated_features.to_csv(existing_features_path, index=False)
    print(f"Признаки сохранены в {existing_features_path}")

    return updated_features


def create_feature_summary(features_path: str = "data/user_features.csv") -> Dict:
    """
    Создает сводку по признакам пользователей.
    
    Returns:
        Словарь со статистикой признаков
    """
    features = pd.read_csv(features_path)
    
    summary = {
        'total_users': len(features),
        'feature_columns': list(features.columns),
        'statistics': {}
    }
    
    # Статистика по числовым признакам
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        summary['statistics'][col] = {
            'mean': float(features[col].mean()),
            'std': float(features[col].std()),
            'min': float(features[col].min()),
            'max': float(features[col].max()),
            'median': float(features[col].median()),
        }
    
    return summary


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'incremental':
        # Инкрементальное обновление
        if len(sys.argv) > 2:
            new_file = sys.argv[2]
            update_features_incremental(new_file)
        else:
            print("Использование: python features.py incremental <path_to_new_file>")
    elif len(sys.argv) > 1 and sys.argv[1] == 'fast':
        extractor = UserFeatureExtractor("data")
        user_features = extractor.build_features_from_all_data(
            use_stats=True,
            enrich_from_raw=False,
        )
        user_features.to_csv("data/user_features.csv", index=False)
        extractor.save()
    else:
        # Полный запуск
        extractor, user_features = run_feature_engineering()
