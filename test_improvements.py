"""
Тестирование улучшений v3.0
- Новый алгоритм для Task 4 (сжатие кулака)
- Проверка импортов и функций
"""

import sys
import numpy as np

# Проверка импортов
print("="*60)
print("🧪 ТЕСТ УЛУЧШЕНИЙ v3.0")
print("="*60)

try:
    from motor_tasks import (
        MOTOR_TASKS,
        calculate_tremor_metrics,
        calculate_finger_tapping_metrics,
        calculate_fist_clenching_metrics
    )
    print("✅ Все функции успешно импортированы")
except ImportError as e:
    print(f"❌ Ошибка импорта: {e}")
    sys.exit(1)

# Тест новой функции сжатия кулака с синтетическими данными
print("\n" + "-"*60)
print("Тест 1: calculate_fist_clenching_metrics()")
print("-"*60)

# Создаем синтетические данные: 5 циклов открытия/закрытия кулака
# Позиции: [запястье, палец1, палец2] чередуются
positions_synthetic = []
timestamps_synthetic = []

for cycle in range(5):
    # Закрытый кулак (маленькие расстояния)
    for frame in range(15):
        t = cycle * 60 + frame
        wrist = (0.5, 0.5)
        finger1 = (0.52, 0.52)  # Близко к запястью
        finger2 = (0.51, 0.53)
        positions_synthetic.extend([wrist, finger1, finger2])
        timestamps_synthetic.append(t / 30.0)

    # Открытый кулак (большие расстояния)
    for frame in range(15):
        t = cycle * 60 + frame + 15
        wrist = (0.5, 0.5)
        finger1 = (0.7, 0.7)  # Далеко от запястья
        finger2 = (0.68, 0.72)
        positions_synthetic.extend([wrist, finger1, finger2])
        timestamps_synthetic.append(t / 30.0)

result = calculate_fist_clenching_metrics(positions_synthetic, timestamps_synthetic)

if 'error' in result:
    print(f"❌ Ошибка: {result['error']}")
else:
    print(f"✅ Циклов выполнено: {result['cycles_completed']}/5")
    print(f"   UPDRS Score: {result['updrs_score']}/4")
    print(f"   Амплитуда: {result['avg_amplitude']:.3f}")
    print(f"   Амплитуда циклов: {result.get('avg_cycle_amplitude', 0):.3f}")
    print(f"   Интерпретация: {result['interpretation']}")

    # Проверка ожидаемого результата
    if result['cycles_completed'] >= 3:
        print("✅ Детекция циклов работает корректно!")
    else:
        print(f"⚠️  Ожидалось >= 3 циклов, получено: {result['cycles_completed']}")

# Тест 2: Проверка Task 4 в списке заданий
print("\n" + "-"*60)
print("Тест 2: Конфигурация Task 4")
print("-"*60)

task_4 = next((t for t in MOTOR_TASKS if t['id'] == 4), None)
if task_4:
    print(f"✅ Task 4: {task_4['name']}")
    print(f"   Тип: {task_4['type']}")
    print(f"   Landmarks: {task_4['landmarks_to_track']}")
    print(f"   Длительность: {task_4['duration']} сек")

    if task_4['type'] == 'fist':
        print("✅ Тип задания корректный (fist)")
    else:
        print(f"❌ Неверный тип: {task_4['type']}")
else:
    print("❌ Task 4 не найден!")

# Тест 3: Проверка tremor metrics (для остальных заданий)
print("\n" + "-"*60)
print("Тест 3: calculate_tremor_metrics() (60 FPS)")
print("-"*60)

# Синтетический тремор 5 Гц (паркинсонический диапазон)
positions_tremor = []
for i in range(180):  # 3 секунды @ 60 FPS
    t = i / 60.0
    freq = 5.0  # Гц
    amplitude = 0.03
    x = 0.5 + amplitude * np.sin(2 * np.pi * freq * t)
    y = 0.5 + amplitude * np.cos(2 * np.pi * freq * t)
    positions_tremor.append((x, y))

tremor_result = calculate_tremor_metrics(positions_tremor, fps=60.0)

if 'error' in tremor_result:
    print(f"❌ Ошибка: {tremor_result['error']}")
else:
    print(f"✅ Доминантная частота: {tremor_result['dominant_frequency']:.1f} Гц")
    print(f"   Тип тремора: {tremor_result['tremor_type']}")
    print(f"   Severity: {tremor_result['severity']}/4")
    print(f"   Интерпретация: {tremor_result['interpretation']}")

    # Проверка FPS
    if 4.0 <= tremor_result['dominant_frequency'] <= 6.5:
        print("✅ FFT анализ работает корректно с 60 FPS!")
    else:
        print(f"⚠️  Ожидалась частота ~5 Гц, получено: {tremor_result['dominant_frequency']:.1f} Гц")

print("\n" + "="*60)
print("🎉 ВСЕ ТЕСТЫ ЗАВЕРШЕНЫ!")
print("="*60)
print("\n💡 Следующий шаг: запустите `python parkin.py` для реального теста")
print("   Проверьте, что Task 4 больше не выдает ложные severity=3\n")
