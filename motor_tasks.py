"""
Модуль моторных заданий UPDRS для диагностики тремора Паркинсона
"""

# Определение моторных заданий
MOTOR_TASKS = [
    {
        "id": 1,
        "name": "Покоящийся тремор",
        "instruction": "🖐️ Покажите ладонь и держите руку неподвижно",
        "duration": 20,  # увеличено с 5 до 20 секунд
        "type": "rest_tremor",
        "landmarks_to_track": [8, 12, 16, 20],  # Кончики пальцев
        "description": "Оценка покоящегося тремора",
        "detailed_instruction": """
Положите руку удобно (можно на колено или стол).
Полностью расслабьте руку и пальцы.
Держите руку неподвижно в течение всего теста.
Старайтесь не напрягаться и дышать спокойно.

Этот тест определяет наличие тремора покоя,
который является одним из основных признаков
болезни Паркинсона.
"""
    },
    {
        "id": 2,
        "name": "Пинцетный захват",
        "instruction": "👌 Соедините кончик большого и указательного пальца",
        "duration": 10,  # увеличено с 3 до 10 секунд
        "type": "pinch",
        "landmarks_to_track": [4, 8],  # Большой и указательный
        "description": "Оценка точности и координации",
        "detailed_instruction": """
Соедините кончики большого и указательного пальца,
как будто держите что-то очень маленькое.
Держите эту позицию стабильно.
Не напрягайте руку слишком сильно.

Тест оценивает точность движений и наличие
постурального тремора (дрожания при удержании позы).
"""
    },
    {
        "id": 3,
        "name": "Finger Tapping (Постукивание)",
        "instruction": "🔄 Быстро касайтесь указательным пальцем большого пальца\n   Как можно БЫСТРЕЕ и ШИРЕ!",
        "duration": 15,  # увеличено с 10 до 15 секунд
        "type": "finger_tapping",
        "landmarks_to_track": [4, 8],
        "description": "Оценка брадикинезии (замедленность движений)",
        "detailed_instruction": """
Быстро и ритмично касайтесь кончиком указательного
пальца кончика большого пальца.
Движения должны быть ШИРОКИМИ (полное раскрытие).
Постукивайте как можно БЫСТРЕЕ.
Старайтесь поддерживать темп до конца теста.

Этот тест выявляет брадикинезию - замедленность
движений, характерную для болезни Паркинсона.
"""
    },
    {
        "id": 4,
        "name": "Сжатие кулака",
        "instruction": "✊ Сожмите и разожмите кулак 5 раз",
        "duration": 15,  # увеличено с 8 до 15 секунд
        "type": "fist",
        "landmarks_to_track": [0, 8, 12],  # Запястье и пальцы
        "description": "Оценка амплитуды движений",
        "detailed_instruction": """
Полностью сожмите кулак, затем полностью раскройте ладонь.
Повторите это движение несколько раз (минимум 5).
Движения должны быть ПОЛНЫМИ и ЧЕТКИМИ.
Старайтесь поддерживать одинаковую амплитуду.

Тест оценивает амплитуду движений и способность
выполнять повторяющиеся действия без затухания.
"""
    },
    {
        "id": 5,
        "name": "Постуральный тремор",
        "instruction": "🖐️ Вытяните руку вперёд и держите на весу",
        "duration": 15,  # увеличено с 5 до 15 секунд
        "type": "postural_tremor",
        "landmarks_to_track": [0, 5, 9, 13, 17],  # Ладонь
        "description": "Оценка постурального тремора",
        "detailed_instruction": """
Вытяните руку вперёд на уровне плеча.
Держите руку горизонтально, пальцы вместе.
Постарайтесь держать руку неподвижно.
Не напрягайтесь слишком сильно.

Тест выявляет постуральный тремор - дрожание
при удержании определенной позы.
"""
    }
]


def get_task_by_id(task_id: int) -> dict:
    """Получить задание по ID"""
    for task in MOTOR_TASKS:
        if task["id"] == task_id:
            return task
    return None


def get_all_tasks() -> list:
    """Получить все задания"""
    return MOTOR_TASKS


def calculate_finger_tapping_metrics(distances: list, timestamps: list) -> dict:
    """
    Анализ finger tapping теста
    distances: расстояния между большим и указательным пальцем
    timestamps: временные метки
    """
    import numpy as np
    
    if len(distances) < 10:
        return {"error": "Недостаточно данных"}
    
    distances = np.array(distances)
    
    # Нормализация
    min_d, max_d = np.min(distances), np.max(distances)
    if max_d - min_d < 0.001:
        return {"error": "Нет движений"}
    
    normalized = (distances - min_d) / (max_d - min_d)
    
    # Подсчёт касаний (переходы через порог 0.3)
    threshold = 0.3
    taps = 0
    was_below = normalized[0] < threshold
    
    for val in normalized[1:]:
        is_below = val < threshold
        if is_below and not was_below:
            taps += 1
        was_below = is_below
    
    # Расчёт метрик
    duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 1
    
    metrics = {
        "total_taps": taps,
        "taps_per_second": taps / duration if duration > 0 else 0,
        "avg_amplitude": float(np.mean(distances)),
        "amplitude_std": float(np.std(distances)),
        "amplitude_decay": float(np.mean(distances[-len(distances)//3:]) - np.mean(distances[:len(distances)//3])),
        "regularity": float(1.0 - np.std(np.diff(distances)) / (np.mean(np.abs(np.diff(distances))) + 0.0001))
    }
    
    # Оценка по шкале UPDRS (0-4)
    tps = metrics["taps_per_second"]
    decay = abs(metrics["amplitude_decay"])
    
    if tps >= 4.0 and decay < 0.02:
        metrics["updrs_score"] = 0  # Норма
        metrics["interpretation"] = "✅ Нормальная скорость и амплитуда"
    elif tps >= 3.0 and decay < 0.05:
        metrics["updrs_score"] = 1
        metrics["interpretation"] = "🔶 Лёгкое замедление или уменьшение амплитуды"
    elif tps >= 2.0:
        metrics["updrs_score"] = 2
        metrics["interpretation"] = "⚡ Умеренное замедление с выраженным утомлением"
    elif tps >= 1.0:
        metrics["updrs_score"] = 3
        metrics["interpretation"] = "⚠️ Сильное замедление, частые остановки"
    else:
        metrics["updrs_score"] = 4
        metrics["interpretation"] = "❌ Едва может выполнить задание"
    
    return metrics


def calculate_fist_clenching_metrics(positions_data: list, timestamps: list) -> dict:
    """
    Анализ теста сжатия кулака (Task 4) - УЛУЧШЕННАЯ ВЕРСИЯ v2.0
    positions_data: список кортежей (wrist_pos, fingers_pos) с координатами
    timestamps: временные метки

    Детектирует циклы открытия/закрытия кулака и оценивает по UPDRS
    Использует гибридный подход: state machine + peak detection
    """
    import numpy as np
    from scipy import signal

    if len(positions_data) < 20:
        return {"error": "Недостаточно данных для анализа"}

    # Извлекаем расстояния от запястья до кончиков пальцев
    # positions_data содержит координаты landmarks [0, 8, 12] (запястье, указательный, средний)
    openness_scores = []

    for i in range(0, len(positions_data), 3):
        if i + 2 < len(positions_data):
            wrist = positions_data[i]
            finger1 = positions_data[i + 1]
            finger2 = positions_data[i + 2]

            # Расстояние от запястья до пальцев (показатель открытости кулака)
            dist1 = np.sqrt((wrist[0] - finger1[0])**2 + (wrist[1] - finger1[1])**2)
            dist2 = np.sqrt((wrist[0] - finger2[0])**2 + (wrist[1] - finger2[1])**2)
            openness = (dist1 + dist2) / 2
            openness_scores.append(openness)

    if len(openness_scores) < 10:
        return {"error": "Недостаточно данных для анализа циклов"}

    openness_scores = np.array(openness_scores)

    # Сглаживание медианным фильтром для устранения шума
    kernel_size = min(7, len(openness_scores) if len(openness_scores) % 2 == 1 else len(openness_scores) - 1)
    if kernel_size < 3:
        kernel_size = 3
    smoothed = signal.medfilt(openness_scores, kernel_size=kernel_size)

    # Нормализация (0 = закрыт, 1 = открыт)
    min_val, max_val = np.min(smoothed), np.max(smoothed)
    amplitude_range = max_val - min_val

    if amplitude_range < 0.02:  # Слишком маленькая амплитуда
        return {
            "cycles_completed": 0,
            "avg_amplitude": float(amplitude_range),
            "regularity": 0.0,
            "updrs_score": 4,
            "interpretation": "❌ Движения почти не обнаружены — не может выполнить задание"
        }

    normalized = (smoothed - min_val) / amplitude_range

    # ═══════════════════════════════════════════════════════════════
    # МЕТОД 1: Улучшенный State Machine (более толерантный)
    # ═══════════════════════════════════════════════════════════════

    # Снизили пороги для большей чувствительности
    CLOSED_THRESHOLD = 0.3  # было 0.4
    OPEN_THRESHOLD = 0.5    # было 0.6
    DEBOUNCE_FRAMES = 3     # требуем стабильности состояния

    cycles_state_machine = 0
    state = "unknown"
    state_counter = 0  # счетчик стабильности состояния
    cycle_amplitudes_sm = []
    last_min_val = None
    last_max_val = None

    # Определяем начальное состояние по первым кадрам
    initial_avg = np.mean(normalized[:min(10, len(normalized))])
    if initial_avg < CLOSED_THRESHOLD:
        state = "closed"
    elif initial_avg > OPEN_THRESHOLD:
        state = "open"

    for i, val in enumerate(normalized):
        # State machine с debouncing
        if val < CLOSED_THRESHOLD:
            if state != "closed":
                state_counter += 1
                if state_counter >= DEBOUNCE_FRAMES:
                    state = "closed"
                    state_counter = 0
                    last_min_val = val
                    if last_max_val is not None:
                        cycle_amplitudes_sm.append(last_max_val - val)
                        last_max_val = None
            else:
                state_counter = 0

        elif val > OPEN_THRESHOLD:
            if state == "closed":
                state_counter += 1
                if state_counter >= DEBOUNCE_FRAMES:
                    state = "open"
                    state_counter = 0
                    cycles_state_machine += 1
                    last_max_val = val
            elif state == "open":
                state_counter = 0
        else:
            # Значение в мертвой зоне [0.3, 0.5]
            state_counter = max(0, state_counter - 1)

    # ═══════════════════════════════════════════════════════════════
    # МЕТОД 2: Peak Detection (запасной метод)
    # ═══════════════════════════════════════════════════════════════

    # Находим пики (открытые состояния) и впадины (закрытые)
    # Минимальная высота пика: 0.4 (40% от диапазона)
    # Минимальное расстояние между пиками: 10 кадров (~0.3 сек при 30 FPS)
    min_peak_height = 0.4
    min_distance = 10

    peaks, peak_properties = signal.find_peaks(
        normalized,
        height=min_peak_height,
        distance=min_distance,
        prominence=0.2  # пик должен быть выраженным
    )

    valleys, valley_properties = signal.find_peaks(
        -normalized,  # инвертируем для поиска впадин
        height=-0.6,  # впадины ниже 0.6
        distance=min_distance,
        prominence=0.2
    )

    cycles_peak_detection = len(peaks)

    # Рассчитываем амплитуды циклов из пиков и впадин
    cycle_amplitudes_peaks = []
    if len(peaks) > 0 and len(valleys) > 0:
        for peak_idx in peaks:
            # Находим ближайшую впадину перед пиком
            valleys_before = valleys[valleys < peak_idx]
            if len(valleys_before) > 0:
                valley_idx = valleys_before[-1]
                amplitude = normalized[peak_idx] - normalized[valley_idx]
                cycle_amplitudes_peaks.append(amplitude)

    # ═══════════════════════════════════════════════════════════════
    # ВЫБОР ЛУЧШЕГО РЕЗУЛЬТАТА
    # ═══════════════════════════════════════════════════════════════

    # Используем метод, который дал больше циклов (более оптимистичный)
    if cycles_peak_detection > cycles_state_machine:
        cycles = cycles_peak_detection
        cycle_amplitudes = cycle_amplitudes_peaks
        detection_method = "peak_detection"
    else:
        cycles = cycles_state_machine
        cycle_amplitudes = cycle_amplitudes_sm
        detection_method = "state_machine"

    # Средняя амплитуда циклов
    avg_cycle_amplitude = float(np.mean(cycle_amplitudes)) if len(cycle_amplitudes) > 0 else 0.5

    # Регулярность (насколько стабильны амплитуды циклов)
    regularity = 1.0 - (float(np.std(cycle_amplitudes)) if len(cycle_amplitudes) > 1 else 0.3)

    # ═══════════════════════════════════════════════════════════════
    # ОЦЕНКА ПО ШКАЛЕ UPDRS (более мягкие критерии)
    # ═══════════════════════════════════════════════════════════════

    # Норма: 5+ циклов за 15 секунд, полная амплитуда
    if cycles >= 5 and avg_cycle_amplitude > 0.6:
        updrs_score = 0
        interpretation = "✅ Нормальная амплитуда и количество сжатий"
    elif cycles >= 4 and avg_cycle_amplitude > 0.45:
        updrs_score = 1
        interpretation = "🔶 Лёгкое снижение амплитуды или замедление"
    elif cycles >= 3 and avg_cycle_amplitude > 0.3:
        updrs_score = 2
        interpretation = "⚡ Умеренное снижение амплитуды и скорости"
    elif cycles >= 2 or avg_cycle_amplitude > 0.2:
        updrs_score = 3
        interpretation = "⚠️ Выраженное снижение — малая амплитуда и медленные движения"
    else:
        updrs_score = 4
        interpretation = "❌ Едва может выполнить — менее 2 циклов или минимальная амплитуда"

    return {
        "cycles_completed": cycles,
        "avg_amplitude": float(amplitude_range),
        "avg_cycle_amplitude": avg_cycle_amplitude,
        "regularity": regularity,
        "updrs_score": updrs_score,
        "interpretation": interpretation,
        "samples_analyzed": len(openness_scores),
        "detection_method": detection_method,  # для отладки
        "peaks_found": len(peaks),  # для отладки
        "valleys_found": len(valleys)  # для отладки
    }


def calculate_tremor_metrics(positions: list, fps: float = 30.0) -> dict:
    """
    Анализ тремора с FFT
    positions: список (x, y) координат
    fps: частота кадров
    """
    import numpy as np
    from scipy import signal
    
    if len(positions) < 30:
        return {"error": "Недостаточно данных (нужно минимум 30 точек)"}
    
    positions = np.array(positions)
    
    # Вычисляем движение
    dx = np.diff(positions[:, 0])
    dy = np.diff(positions[:, 1])
    movement = np.sqrt(dx**2 + dy**2)
    
    # Фильтрация выбросов (медианный фильтр)
    movement_filtered = signal.medfilt(movement, kernel_size=5)
    
    # Исключаем первые 2 секунды (время адаптации)
    start_idx = min(int(2 * fps), len(movement_filtered) // 3)
    movement_clean = movement_filtered[start_idx:]
    
    if len(movement_clean) < 20:
        movement_clean = movement_filtered
    
    # Базовые метрики
    avg_movement = float(np.mean(movement_clean))
    std_movement = float(np.std(movement_clean))
    max_movement = float(np.max(movement_clean))
    
    # FFT анализ
    n = len(movement_clean)
    fft_result = np.fft.fft(movement_clean)
    frequencies = np.fft.fftfreq(n, d=1/fps)
    
    # Берём только положительные частоты
    positive_mask = frequencies > 0
    freqs = frequencies[positive_mask]
    power = np.abs(fft_result[positive_mask])**2
    
    # Нормализация мощности
    if np.sum(power) > 0:
        power_normalized = power / np.sum(power)
    else:
        power_normalized = power
    
    # Доминирующая частота
    if len(power) > 0:
        dominant_idx = np.argmax(power)
        dominant_freq = float(freqs[dominant_idx])
    else:
        dominant_freq = 0.0
    
    # Энергия в диапазонах частот
    parkinsonian_band = (freqs >= 4) & (freqs <= 6)
    essential_band = (freqs >= 6) & (freqs <= 9)
    physiological_band = (freqs >= 10) & (freqs <= 12)
    
    energy_parkinsonian = float(np.sum(power_normalized[parkinsonian_band])) if np.any(parkinsonian_band) else 0.0
    energy_essential = float(np.sum(power_normalized[essential_band])) if np.any(essential_band) else 0.0
    energy_physiological = float(np.sum(power_normalized[physiological_band])) if np.any(physiological_band) else 0.0
    
    # Классификация тремора
    if std_movement < 0.025:
        tremor_type = "none"
        interpretation = "✅ Рука стабильна — тремор не обнаружен"
        severity = 0
    elif std_movement < 0.05:
        tremor_type = "mild"
        interpretation = "🔶 Лёгкая нестабильность — в пределах нормы"
        severity = 1
    elif energy_parkinsonian > 0.3 and 4 <= dominant_freq <= 6:
        tremor_type = "parkinsonian"
        interpretation = f"⚠️ Признаки паркинсонического тремора (частота {dominant_freq:.1f} Гц)"
        severity = 3
    elif energy_essential > 0.3 and 6 <= dominant_freq <= 9:
        tremor_type = "essential"
        interpretation = f"⚡ Признаки эссенциального тремора (частота {dominant_freq:.1f} Гц)"
        severity = 2
    elif std_movement < 0.10:
        tremor_type = "moderate"
        interpretation = "⚡ Умеренная нестабильность — рекомендуется наблюдение"
        severity = 2
    else:
        tremor_type = "significant"
        interpretation = "⚠️ Выраженный тремор — рекомендуется консультация специалиста"
        severity = 3
    
    return {
        "avg_amplitude": avg_movement,
        "std_amplitude": std_movement,
        "max_amplitude": max_movement,
        "dominant_frequency": dominant_freq,
        "energy_4_6_hz": energy_parkinsonian,
        "energy_6_9_hz": energy_essential,
        "energy_10_12_hz": energy_physiological,
        "tremor_type": tremor_type,
        "severity": severity,
        "interpretation": interpretation,
        "samples_analyzed": len(movement_clean)
    }
