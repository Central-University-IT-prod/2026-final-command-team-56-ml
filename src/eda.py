"""
EDA: Анализ транзакционных данных для дейтинг-сервиса.
Цель: понять структуру данных, категории трат, паттерны поведения пользователей.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import glob


def load_sample_data(data_dir: str, n_files: int = 3, rows_per_file: int = 10000) -> pd.DataFrame:
    """Загружает выборку данных из нескольких файлов для анализа."""
    data_path = Path(data_dir)
    all_files = sorted(glob.glob(str(data_path / "prod_data*" / "transaction_*.csv")))
    
    dfs = []
    for file in all_files[:n_files]:
        df = pd.read_csv(file, nrows=rows_per_file)
        dfs.append(df)
    
    return pd.concat(dfs, ignore_index=True)


def analyze_data(df: pd.DataFrame) -> None:
    """Проводит базовый анализ данных."""
    print("=" * 60)
    print("ОБЩИЙ АНАЛИЗ ДАННЫХ")
    print("=" * 60)
    
    print(f"\nРазмер данных: {df.shape[0]:,} строк, {df.shape[1]} колонок")
    print(f"\nКолонки и типы данных:\n{df.dtypes}")
    print(f"\nПропуски:\n{df.isnull().sum()}")
    print(f"\nПервые 5 строк:\n{df.head()}")
    
    # Анализ категорий
    print("\n" + "=" * 60)
    print("АНАЛИЗ КАТЕГОРИЙ ТРАТ")
    print("=" * 60)
    
    category_stats = df.groupby('category_nm').agg({
        'transaction_rk': 'count',
        'party_rk': 'nunique'
    }).rename(columns={
        'transaction_rk': 'transaction_count',
        'party_rk': 'unique_users'
    }).sort_values('transaction_count', ascending=False)
    
    print(f"\nВсего категорий: {df['category_nm'].nunique()}")
    print(f"\nТоп-20 категорий по количеству транзакций:\n{category_stats.head(20)}")
    
    # Анализ мерчантов
    print("\n" + "=" * 60)
    print("АНАЛИЗ МЕРЧАНТОВ")
    print("=" * 60)
    
    merchant_stats = df.groupby('merchant_nm').agg({
        'transaction_rk': 'count',
        'category_nm': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
    }).rename(columns={
        'transaction_rk': 'transaction_count',
        'category_nm': 'main_category'
    }).sort_values('transaction_count', ascending=False)
    
    print(f"\nВсего мерчантов: {df['merchant_nm'].nunique()}")
    print(f"\nТоп-20 мерчантов:\n{merchant_stats.head(20)}")
    
    # Анализ активности пользователей
    print("\n" + "=" * 60)
    print("АНАЛИЗ ПОЛЬЗОВАТЕЛЕЙ")
    print("=" * 60)
    
    user_stats = df.groupby('party_rk').agg({
        'transaction_rk': 'count',
        'category_nm': 'nunique',
        'merchant_nm': 'nunique'
    }).rename(columns={
        'transaction_rk': 'total_transactions',
        'category_nm': 'unique_categories',
        'merchant_nm': 'unique_merchants'
    })
    
    print(f"\nВсего пользователей: {df['party_rk'].nunique():,}")
    print(f"\nСтатистика по транзакциям на пользователя:\n{user_stats['total_transactions'].describe()}")
    print(f"\nСтатистика по категориям на пользователя:\n{user_stats['unique_categories'].describe()}")
    
    # Анализ по датам
    print("\n" + "=" * 60)
    print("ВРЕМЕННОЙ АНАЛИЗ")
    print("=" * 60)
    
    df['real_transaction_dttm'] = pd.to_datetime(df['real_transaction_dttm'])
    df['date'] = df['real_transaction_dttm'].dt.date
    df['hour'] = df['real_transaction_dttm'].dt.hour
    df['day_of_week'] = df['real_transaction_dttm'].dt.day_name()
    
    daily_stats = df.groupby('date').agg({
        'transaction_rk': 'count',
        'party_rk': 'nunique'
    }).rename(columns={
        'transaction_rk': 'transactions',
        'party_rk': 'active_users'
    })
    
    print(f"\nДиапазон дат: {df['date'].min()} - {df['date'].max()}")
    print(f"\nСтатистика по дням:\n{daily_stats.describe()}")
    
    hourly_stats = df.groupby('hour')['transaction_rk'].count()
    print(f"\nТранзакции по часам суток:\n{hourly_stats}")
    
    dow_stats = df.groupby('day_of_week')['transaction_rk'].count()
    print(f"\nТранзакции по дням недели:\n{dow_stats}")
    
    # Анализ кодов мерчантов
    print("\n" + "=" * 60)
    print("АНАЛИЗ КОДОВ МЕРЧАНТОВ (MCC)")
    print("=" * 60)
    
    mcc_stats = df.groupby('merchant_type_code').agg({
        'transaction_rk': 'count',
        'category_nm': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
    }).rename(columns={
        'transaction_rk': 'transaction_count',
        'category_nm': 'main_category'
    }).sort_values('transaction_count', ascending=False)
    
    print(f"\nВсего MCC кодов: {df['merchant_type_code'].nunique()}")
    print(f"\nТоп-20 MCC кодов:\n{mcc_stats.head(20)}")
    
    return {
        'category_stats': category_stats,
        'merchant_stats': merchant_stats,
        'user_stats': user_stats,
        'mcc_stats': mcc_stats
    }


def create_user_profile_sample(df: pd.DataFrame, n_users: int = 5) -> pd.DataFrame:
    """Создаёт пример профиля пользователя на основе транзакций."""
    sample_users = df['party_rk'].unique()[:n_users]
    
    profiles = []
    for user in sample_users:
        user_df = df[df['party_rk'] == user]
        
        profile = {
            'party_rk': user,
            'total_transactions': len(user_df),
            'unique_categories': user_df['category_nm'].nunique(),
            'unique_merchants': user_df['merchant_nm'].nunique(),
            'top_categories': ', '.join(user_df['category_nm'].value_counts().head(3).index.tolist()),
            'active_days': user_df['date'].nunique(),
            'avg_transactions_per_day': len(user_df) / user_df['date'].nunique() if user_df['date'].nunique() > 0 else 0
        }
        profiles.append(profile)
    
    return pd.DataFrame(profiles)


if __name__ == "__main__":
    # Загружаем выборку данных
    print("Загрузка данных...")
    df = load_sample_data("data", n_files=2, rows_per_file=50000)
    
    # Проводим анализ
    stats = analyze_data(df)
    
    # Примеры профилей пользователей
    print("\n" + "=" * 60)
    print("ПРИМЕРЫ ПРОФИЛЕЙ ПОЛЬЗОВАТЕЛЕЙ")
    print("=" * 60)
    profiles = create_user_profile_sample(df, n_users=10)
    print(profiles.to_string())
