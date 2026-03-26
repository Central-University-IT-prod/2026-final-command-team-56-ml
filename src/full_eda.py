"""
Оптимизированный EDA по всем транзакционным данным (274 файла).
Анализирует каждый файл полностью, накапливает статистику инкрементально.
Использует оптимизированное чтение с указанием типов данных.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import glob
from typing import Dict, List
import pickle
import warnings
warnings.filterwarnings('ignore')


def get_all_files(data_dir: str) -> List[str]:
    """Получает список всех CSV файлов."""
    all_files = glob.glob(f"{data_dir}/prod_data*/*.csv")
    return sorted(all_files)


def fast_file_stats(file_path: str) -> Dict:
    """
    Быстро собирает статистику по файлу с минимальным потреблением памяти.
    Читает только нужные колонки.
    """
    # Читаем с указанием типов для экономии памяти
    df = pd.read_csv(
        file_path,
        dtype={
            'party_rk': 'string',
            'transaction_rk': 'string',
            'merchant_type_code': 'int32',
            'merchant_nm': 'string',
            'category_nm': 'string'
        },
        parse_dates=['real_transaction_dttm']
    )
    
    stats = {
        'rows': len(df),
        'category_counts': {},
        'merchant_counts': {},
        'mcc_counts': {},
        'hour_counts': {},
        'dow_counts': {},
        'date_min': None,
        'date_max': None,
        'missing_category': df['category_nm'].isnull().sum(),
        'missing_merchant': df['merchant_nm'].isnull().sum(),
    }
    
    # Категории
    if 'category_nm' in df.columns:
        stats['category_counts'] = df['category_nm'].value_counts().to_dict()
    
    # Мерчанты
    if 'merchant_nm' in df.columns:
        stats['merchant_counts'] = df['merchant_nm'].value_counts().to_dict()
    
    # MCC коды
    if 'merchant_type_code' in df.columns:
        stats['mcc_counts'] = df['merchant_type_code'].value_counts().to_dict()
    
    # Временная статистика
    df['hour'] = df['real_transaction_dttm'].dt.hour
    df['day_of_week'] = df['real_transaction_dttm'].dt.dayofweek
    df['date'] = df['real_transaction_dttm'].dt.date
    
    stats['hour_counts'] = df['hour'].value_counts().to_dict()
    stats['dow_counts'] = df['day_of_week'].value_counts().to_dict()
    
    date_min = df['date'].min()
    date_max = df['date'].max()
    stats['date_min'] = date_min if pd.notna(date_min) else None
    stats['date_max'] = date_max if pd.notna(date_max) else None
    
    # Пользователи
    if 'party_rk' in df.columns:
        user_stats = df.groupby('party_rk').agg(
            transactions=('transaction_rk', 'count'),
            categories=('category_nm', 'nunique'),
            merchants=('merchant_nm', 'nunique'),
            active_days=('date', 'nunique'),
            mcc_codes=('merchant_type_code', 'nunique')
        )
        stats['user_stats'] = user_stats
    else:
        stats['user_stats'] = None
    
    # Очищаем память
    del df
    
    return stats


def merge_stats(cumulative: Dict, new_stats: Dict) -> Dict:
    """Объединяет новую статистику с накопленной."""
    cumulative['total_rows'] += new_stats['rows']
    cumulative['total_files'] += 1
    cumulative['missing_category'] += new_stats['missing_category']
    cumulative['missing_merchant'] += new_stats['missing_merchant']
    
    # Даты
    if new_stats['date_min']:
        if cumulative['date_min'] is None or new_stats['date_min'] < cumulative['date_min']:
            cumulative['date_min'] = new_stats['date_min']
    if new_stats['date_max']:
        if cumulative['date_max'] is None or new_stats['date_max'] > cumulative['date_max']:
            cumulative['date_max'] = new_stats['date_max']
    
    # Словари счетчиков
    for key in ['category_counts', 'merchant_counts', 'mcc_counts', 'hour_counts', 'dow_counts']:
        for k, v in new_stats[key].items():
            cumulative[key][k] = cumulative[key].get(k, 0) + v
    
    # Пользователи
    if new_stats['user_stats'] is not None:
        cumulative['user_stats_list'].append(new_stats['user_stats'])
    
    return cumulative


def save_progress(stats: Dict, step: int) -> None:
    """Сохраняет промежуточный прогресс."""
    with open(f"data/eda_progress_{step:03d}.pkl", 'wb') as f:
        pickle.dump(stats, f)


def load_last_progress() -> tuple:
    """Загружает последний сохраненный прогресс."""
    progress_files = sorted(glob.glob("data/eda_progress_*.pkl"))
    if progress_files:
        last_file = progress_files[-1]
        with open(last_file, 'rb') as f:
            stats = pickle.load(f)
        step = int(Path(last_file).stem.split('_')[-1])
        print(f"Загружен прогресс с шага {step}")
        return stats, step
    return None, 0


def incremental_eda(data_dir: str = "data") -> Dict:
    """
    EDA по всем данным с инкрементальным накоплением статистики.
    """
    print("="*70)
    print("ИНКРЕМЕНТАЛЬНЫЙ EDA АНАЛИЗ ВСЕХ ДАННЫХ")
    print("="*70)
    
    files = get_all_files(data_dir)
    print(f"Найдено файлов: {len(files)}")
    
    # Проверяем прогресс
    cumulative_stats, start_step = load_last_progress()
    
    if cumulative_stats is None:
        # Инициализация
        cumulative_stats = {
            'total_rows': 0,
            'total_files': 0,
            'category_counts': {},
            'merchant_counts': {},
            'mcc_counts': {},
            'hour_counts': {},
            'dow_counts': {},
            'user_stats_list': [],
            'date_min': None,
            'date_max': None,
            'missing_category': 0,
            'missing_merchant': 0,
        }
    
    # Обработка каждого файла
    for i, file_path in enumerate(files):
        if i < start_step:
            continue
            
        file_name = Path(file_path).name
        print(f"\n[{i+1}/{len(files)}] Обработка: {file_name}")
        
        try:
            file_stats = fast_file_stats(file_path)
            print(f"  Строк: {file_stats['rows']:,}")
            
            cumulative_stats = merge_stats(cumulative_stats, file_stats)
            
            # Сохраняем каждые 10 файлов
            if (i + 1) % 10 == 0:
                save_progress(cumulative_stats, i + 1)
                print(f"  ✓ Прогресс сохранен")
        except Exception as e:
            print(f"  ✗ Ошибка: {e}")
            continue
    
    # Финальное сохранение
    save_progress(cumulative_stats, len(files))
    
    # Агрегация пользовательской статистики
    print("\n" + "="*70)
    print("АГРЕГАЦИЯ ПОЛЬЗОВАТЕЛЬСКОЙ СТАТИСТИКИ")
    print("="*70)
    
    if cumulative_stats['user_stats_list']:
        print("Объединение данных пользователей...")
        all_user_stats = pd.concat(cumulative_stats['user_stats_list'], axis=0)
        
        print("Группировка по пользователям...")
        final_user_stats = all_user_stats.groupby(level=0).agg({
            'transactions': 'sum',
            'categories': 'max',
            'merchants': 'max',
            'active_days': 'sum',
            'mcc_codes': 'max'
        })
        cumulative_stats['final_user_stats'] = final_user_stats
        print(f"Всего уникальных пользователей: {len(final_user_stats):,}")
        
        # Сохраняем пользовательскую статистику
        final_user_stats.to_csv("data/user_aggregated_stats.csv")
        print("Статистика пользователей сохранена в data/user_aggregated_stats.csv")
    else:
        cumulative_stats['final_user_stats'] = None
    
    # Печатаем финальный отчет
    print_final_report(cumulative_stats)
    
    # Сохраняем финальную статистику
    with open("data/final_stats.pkl", 'wb') as f:
        pickle.dump(cumulative_stats, f)
    
    return cumulative_stats


def print_final_report(stats: Dict) -> None:
    """Печатает финальный отчет по всем данным."""
    print("\n" + "="*70)
    print("ФИНАЛЬНЫЙ ОТЧЕТ ПО ВСЕМ ДАННЫМ")
    print("="*70)
    
    print(f"\n1. ОБЪЕМ ДАННЫХ:")
    print(f"   Файлов обработано: {stats['total_files']}")
    print(f"   Всего транзакций: {stats['total_rows']:,}")
    print(f"   Диапазон дат: {stats['date_min']} — {stats['date_max']}")
    
    print(f"\n2. КАТЕГОРИИ (пропуски: {stats['missing_category']:,}):")
    sorted_cats = sorted(stats['category_counts'].items(), key=lambda x: x[1], reverse=True)
    print(f"   Всего категорий: {len(sorted_cats)}")
    print(f"   Топ-20 категорий:")
    for cat, count in sorted_cats[:20]:
        pct = count / stats['total_rows'] * 100
        print(f"     {cat}: {count:,} ({pct:.2f}%)")
    
    print(f"\n3. МЕРЧАНТЫ (пропуски: {stats['missing_merchant']:,}):")
    sorted_merchants = sorted(stats['merchant_counts'].items(), key=lambda x: x[1], reverse=True)
    print(f"   Всего мерчантов: {len(sorted_merchants)}")
    print(f"   Топ-20 мерчантов:")
    for merch, count in sorted_merchants[:20]:
        pct = count / stats['total_rows'] * 100
        print(f"     {merch}: {count:,} ({pct:.2f}%)")
    
    print(f"\n4. MCC КОДЫ:")
    sorted_mcc = sorted(stats['mcc_counts'].items(), key=lambda x: x[1], reverse=True)
    print(f"   Всего MCC кодов: {len(sorted_mcc)}")
    print(f"   Топ-20 MCC кодов:")
    for mcc, count in sorted_mcc[:20]:
        pct = count / stats['total_rows'] * 100
        print(f"     {mcc}: {count:,} ({pct:.2f}%)")
    
    print(f"\n5. ВРЕМЕННАЯ СТАТИСТИКА:")
    dow_names = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
    sorted_dow = sorted(stats['dow_counts'].items())
    print(f"   По дням недели:")
    for dow, count in sorted_dow:
        pct = count / stats['total_rows'] * 100
        print(f"     {dow_names[dow]}: {count:,} ({pct:.2f}%)")
    
    print(f"   По часам суток (пик):")
    sorted_hours = sorted(stats['hour_counts'].items(), key=lambda x: x[1], reverse=True)
    for hour, count in sorted_hours[:5]:
        pct = count / stats['total_rows'] * 100
        print(f"     {hour:02d}:00: {count:,} ({pct:.2f}%)")
    
    print(f"\n6. ПОЛЬЗОВАТЕЛИ:")
    if stats['final_user_stats'] is not None:
        user_stats = stats['final_user_stats']
        print(f"   Всего пользователей: {len(user_stats):,}")
        print(f"   Статистика по транзакциям на пользователя:")
        print(f"     Среднее: {user_stats['transactions'].mean():.2f}")
        print(f"     Медиана: {user_stats['transactions'].median():.2f}")
        print(f"     Мин: {user_stats['transactions'].min()}")
        print(f"     Макс: {user_stats['transactions'].max()}")
        print(f"     Std: {user_stats['transactions'].std():.2f}")
        
        # Сегментация
        user_stats_copy = user_stats.copy()
        user_stats_copy['segment'] = pd.cut(
            user_stats_copy['transactions'],
            bins=[0, 5, 20, 50, 100, float('inf')],
            labels=['1-5', '6-20', '21-50', '51-100', '100+']
        )
        segment_dist = user_stats_copy['segment'].value_counts().sort_index()
        print(f"\n   Сегментация по кол-ву транзакций:")
        for seg, cnt in segment_dist.items():
            pct = cnt / len(user_stats) * 100
            print(f"     {seg}: {cnt:,} ({pct:.2f}%)")
    
    # Сохранение отчета в файл
    with open("data/final_eda_report.txt", 'w', encoding='utf-8') as f:
        f.write("ФИНАЛЬНЫЙ ОТЧЕТ EDA\n")
        f.write("="*70 + "\n\n")
        f.write(f"Файлов: {stats['total_files']}\n")
        f.write(f"Всего транзакций: {stats['total_rows']:,}\n")
        f.write(f"Диапазон дат: {stats['date_min']} — {stats['date_max']}\n\n")
        
        f.write("КАТЕГОРИИ (Топ-30)\n")
        for cat, count in sorted_cats[:30]:
            pct = count / stats['total_rows'] * 100
            f.write(f"{cat}: {count:,} ({pct:.2f}%)\n")
        
        f.write("\nМЕРЧАНТЫ (Топ-30)\n")
        for merch, count in sorted_merchants[:30]:
            pct = count / stats['total_rows'] * 100
            f.write(f"{merch}: {count:,} ({pct:.2f}%)\n")
        
        f.write("\nMCC КОДЫ (Топ-30)\n")
        for mcc, count in sorted_mcc[:30]:
            pct = count / stats['total_rows'] * 100
            f.write(f"{mcc}: {count:,} ({pct:.2f}%)\n")
        
        f.write("\nВРЕМЕННАЯ СТАТИСТИКА\n")
        f.write("По дням недели:\n")
        for dow, count in sorted_dow:
            pct = count / stats['total_rows'] * 100
            f.write(f"  {dow_names[dow]}: {count:,} ({pct:.2f}%)\n")
        
        f.write("\nПо часам (Топ-10):\n")
        for hour, count in sorted_hours[:10]:
            pct = count / stats['total_rows'] * 100
            f.write(f"  {hour:02d}:00: {count:,} ({pct:.2f}%)\n")
    
    print(f"\nОтчет сохранен в data/final_eda_report.txt")


def main():
    """Основной пайплайн EDA."""
    stats = incremental_eda("data")
    
    print("\n" + "="*70)
    print("EDA ЗАВЕРШЕН")
    print("="*70)
    
    return stats


if __name__ == "__main__":
    stats = main()
