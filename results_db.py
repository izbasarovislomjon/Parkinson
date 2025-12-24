"""
Модуль для сохранения и анализа результатов тестирования
Поддерживает демографические данные
"""

import csv
import os
import json
from datetime import datetime
from pathlib import Path


RESULTS_DIR = Path(__file__).parent / "results"
CSV_FILE = RESULTS_DIR / "patients_data.csv"


def ensure_results_dir():
    """Создаёт папку results если её нет"""
    RESULTS_DIR.mkdir(exist_ok=True)


def save_result(patient_data: dict, test_results: dict) -> str:
    """
    Сохраняет результаты теста
    patient_data: {name, age, gender, dominant_hand}
    test_results: результаты теста
    """
    ensure_results_dir()
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    patient_name = patient_data.get("name", "Unknown")
    
    # Полный объект результата
    result_data = {
        "patient_info": patient_data,
        "timestamp": timestamp,
        "test_results": test_results
    }
    
    # Сохраняем JSON отчёт
    safe_name = "".join(c for c in patient_name if c.isalnum() or c in (' ', '_', '-')).strip()
    json_filename = f"{safe_name.replace(' ', '_')}_{date_str}.json"
    json_path = RESULTS_DIR / json_filename
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    
    # Добавляем в CSV для сравнения
    csv_exists = CSV_FILE.exists()
    
    # Собираем данные для CSV
    csv_row = {
        "timestamp": timestamp,
        "patient_name": patient_name,
        "age": patient_data.get("age", ""),
        "gender": patient_data.get("gender", ""),
        "dominant_hand": patient_data.get("dominant_hand", ""),
        
        "avg_amplitude": test_results.get("avg_amplitude", ""),
        "std_amplitude": test_results.get("std_amplitude", ""),
        "dominant_frequency": test_results.get("dominant_frequency", ""),
        "tremor_type": test_results.get("tremor_type", ""),
        "severity": test_results.get("severity", ""),
        "interpretation": test_results.get("interpretation", "")
    }
    
    # Добавляем результаты моторных заданий если есть
    for i in range(1, 6):
        task_key = f"task_{i}"
        if task_key in test_results:
            task = test_results[task_key]
            csv_row[f"task_{i}_score"] = task.get("updrs_score", task.get("severity", ""))
    
    with open(CSV_FILE, 'a', newline='', encoding='utf-8') as f:
        # Обновляем заголовки если появились новые поля
        all_fields = list(csv_row.keys())
        writer = csv.DictWriter(f, fieldnames=all_fields)
        
        if not csv_exists:
            writer.writeheader()
        writer.writerow(csv_row)
    
    return str(json_path)


def load_patient_history(patient_name: str) -> list:
    """Загружает историю тестов пациента"""
    history = []
    if not RESULTS_DIR.exists():
        return history
    
    safe_name = "".join(c for c in patient_name if c.isalnum() or c in (' ', '_', '-')).strip()
    for json_file in RESULTS_DIR.glob(f"{safe_name.replace(' ', '_')}*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                history.append(data)
        except:
            pass
    
    history.sort(key=lambda x: x.get("timestamp", ""))
    return history


def compare_results(patient_name: str) -> str:
    """Сравнивает результаты пациента"""
    history = load_patient_history(patient_name)
    
    if len(history) < 2:
        return "Недостаточно данных для сравнения (нужно минимум 2 теста)"
    
    report = []
    report.append(f"\n📊 ИСТОРИЯ ТЕСТОВ: {patient_name}")
    report.append("="*60)
    
    for i, test in enumerate(history, 1):
        results = test.get("test_results", {})
        ts = test.get("timestamp", "N/A")
        freq = results.get('dominant_frequency', 0)
        report.append(f"{i}. {ts} | {freq:.1f} Гц | {results.get('tremor_type', 'N/A')}")
    
    # Динамика
    first = history[0].get("test_results", {}).get("std_amplitude", 0)
    last = history[-1].get("test_results", {}).get("std_amplitude", 0)
    
    report.append("-" * 60)
    if last < first:
        change = ((first - last) / first) * 100 if first > 0 else 0
        report.append(f"✅ Улучшение стабильности на {change:.1f}%")
    elif last > first:
        change = ((last - first) / first) * 100 if first > 0 else 0
        report.append(f"⚠️ Ухудшение стабильности на {change:.1f}%")
    else:
        report.append("➡️ Без изменений")
    
    return "\n".join(report)
