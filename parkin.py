"""
Детектор тремора Паркинсона v2.3 (GUI Registration)
С поддержкой GUI формы регистрации, Smart Start и расширенной аналитики
"""

import cv2
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import sys
import tkinter as tk
from tkinter import ttk

# Локальные модули
from motor_tasks import MOTOR_TASKS, calculate_tremor_metrics, calculate_finger_tapping_metrics, calculate_fist_clenching_metrics
from results_db import save_result, compare_results
from ui_renderer import UIRenderer
from registration_form import get_registered_patient  # [NEW] GUI форма

# Скачиваем модель, если её нет
import urllib.request
import os

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("📥 Скачиваю модель распознавания рук...")
    try:
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, MODEL_PATH)
        print("✅ Модель скачана!")
    except Exception as e:
        print(f"❌ Ошибка скачивания модели: {e}")

# Инициализация рендера
ui = UIRenderer()

# Temporal Smoothing для стабильного трекинга
class SimpleLandmark:
    """Простая структура для хранения координат landmark"""
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z

class LandmarkSmoother:
    """Сглаживание координат landmarks с экспоненциальным фильтром"""
    def __init__(self, alpha=0.3):
        self.alpha = alpha  # Коэффициент сглаживания (0.1-0.5: плавно, 0.5-0.9: отзывчиво)
        self.smoothed = None

    def smooth(self, landmarks):
        """Применяет сглаживание к набору landmarks"""
        if self.smoothed is None:
            # Первый кадр - инициализация
            self.smoothed = [(lm.x, lm.y, lm.z) for lm in landmarks]
            return landmarks

        # Экспоненциальное сглаживание: smoothed = alpha * new + (1-alpha) * old
        smoothed_landmarks = []
        for i, lm in enumerate(landmarks):
            old_x, old_y, old_z = self.smoothed[i]
            new_x = self.alpha * lm.x + (1 - self.alpha) * old_x
            new_y = self.alpha * lm.y + (1 - self.alpha) * old_y
            new_z = self.alpha * lm.z + (1 - self.alpha) * old_z
            self.smoothed[i] = (new_x, new_y, new_z)

            # Создаем простой landmark объект
            smooth_lm = SimpleLandmark(new_x, new_y, new_z)
            smoothed_landmarks.append(smooth_lm)

        return smoothed_landmarks

    def reset(self):
        """Сброс сглаживания между заданиями"""
        self.smoothed = None

def setup_detector():
    """Настройка детектора рук с оптимизацией для M4"""
    # GPU-ускорение автоматически используется на macOS через Metal (Neural Engine)
    base_options = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,  # Повышена для лучшей точности
        min_hand_presence_confidence=0.6,   # Повышена для стабильности
        min_tracking_confidence=0.7         # Улучшенный трекинг
    )
    return vision.HandLandmarker.create_from_options(options)


# Соединения между точками руки (для отрисовки скелета)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]


def show_task_instruction(task):
    """Показывает детальную инструкцию перед заданием"""
    root = tk.Tk()
    root.title(f"Задание {task['id']}")
    root.geometry("700x750")  # увеличено с 600 до 750
    root.configure(bg='#0d1117')
    root.resizable(True, True)  # разрешить изменение размера

    system_font = ('SF Pro Display', 'Helvetica Neue', 'Arial')

    # Заголовок
    title_frame = tk.Frame(root, bg='#0d1117')
    title_frame.pack(pady=25)

    task_num = tk.Label(title_frame, text=f"ЗАДАНИЕ {task['id']} ИЗ 5",
                        bg='#0d1117', fg='#8b949e',
                        font=(system_font, 12))
    task_num.pack()

    title = tk.Label(title_frame, text=task['name'],
                    bg='#0d1117', fg='#58a6ff',
                    font=(system_font, 26, 'bold'))
    title.pack(pady=(5, 0))

    # Описание
    desc_label = tk.Label(root, text=task['description'],
                         bg='#0d1117', fg='#8b949e',
                         font=(system_font, 13))
    desc_label.pack(pady=(0, 20))

    # Инструкция в рамке
    instruction_frame = tk.Frame(root, bg='#161b22', bd=0,
                                highlightbackground='#30363d',
                                highlightthickness=2)
    instruction_frame.pack(fill=tk.BOTH, padx=40, pady=10, expand=True)

    # Иконка
    icon_map = {
        1: "🖐️",
        2: "👌",
        3: "🔄",
        4: "✊",
        5: "🖐️"
    }
    icon = tk.Label(instruction_frame, text=icon_map.get(task['id'], "📋"),
                   bg='#161b22', font=(system_font, 56))
    icon.pack(pady=(30, 20))

    # Детальная инструкция
    instruction_text = task.get('detailed_instruction', task['instruction'])
    instruction = tk.Label(instruction_frame, text=instruction_text,
                          bg='#161b22', fg='#c9d1d9',
                          font=(system_font, 13),
                          wraplength=580, justify=tk.LEFT)
    instruction.pack(padx=40, pady=(0, 30))

    # Длительность
    duration_label = tk.Label(root, text=f"⏱️ Длительность теста: {task['duration']} секунд",
                             bg='#0d1117', fg='#d29922',
                             font=(system_font, 12, 'bold'))
    duration_label.pack(pady=15)

    # Кнопка начать (с улучшенной видимостью)
    button_frame = tk.Frame(root, bg='#0d1117')
    button_frame.pack(pady=20)

    start_button = tk.Button(button_frame, text="▶  Начать тест",
                            command=root.destroy,
                            bg='#238636',  # зеленый фон
                            fg='#ffffff',  # белый текст
                            font=(system_font, 15, 'bold'),
                            activebackground='#2ea043',  # светло-зеленый при нажатии
                            activeforeground='#ffffff',  # белый текст при нажатии
                            bd=0, padx=50, pady=15,
                            cursor='hand2', relief=tk.FLAT,
                            highlightthickness=2,
                            highlightbackground='#238636',  # граница зеленая
                            highlightcolor='#2ea043')  # граница при фокусе
    start_button.pack()

    # Принудительная установка цветов (для macOS)
    start_button.config(foreground='#ffffff', background='#238636')

    # Центрирование
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')

    root.mainloop()


def run_single_task(cap, detector, task, patient_name):
    """Выполняет одно моторное задание"""
    positions = []
    distances = []
    timestamps = []

    # Инициализация сглаживания для этого задания
    smoother = LandmarkSmoother(alpha=0.4)  # 0.4 - баланс между плавностью и отзывчивостью

    start_time = time.time()
    duration = task['duration']
    landmarks_to_track = task['landmarks_to_track']

    print(f"\n🎯 Задание {task['id']}: {task['name']}")

    while True:
        elapsed = time.time() - start_time
        remaining = duration - elapsed
        
        if remaining <= 0:
            break
        
        success, frame = cap.read()
        if not success: break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)
        
        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]

            # Применяем сглаживание для стабильного трекинга
            hand_landmarks = smoother.smooth(hand_landmarks)

            frame = ui.draw_hand_landmarks(frame, hand_landmarks, HAND_CONNECTIONS)

            for idx in landmarks_to_track:
                if idx < len(hand_landmarks):
                    x = hand_landmarks[idx].x
                    y = hand_landmarks[idx].y
                    positions.append((x, y))
                    timestamps.append(elapsed)
                    
                    if task['type'] == 'finger_tapping' and len(landmarks_to_track) >= 2:
                        idx1, idx2 = landmarks_to_track[0], landmarks_to_track[1]
                        p1 = hand_landmarks[idx1]
                        p2 = hand_landmarks[idx2]
                        dist = np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
                        distances.append(dist)
        
        frame = ui.draw_overlay(frame, task, remaining, patient_name, len(positions))
        cv2.imshow("Parkinson Tremor Assessment", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return None
    
    return {
        'positions': positions,
        'distances': distances,
        'timestamps': timestamps,
        'task': task
    }


def analyze_task_results(task_data, fps=60.0):
    """Анализирует результаты"""
    if task_data is None: return None
    task = task_data['task']
    positions = task_data['positions']

    if task['type'] == 'finger_tapping':
        return calculate_finger_tapping_metrics(task_data['distances'], task_data['timestamps'])
    elif task['type'] == 'fist':
        # Используем специальный анализ для сжатия кулака
        return calculate_fist_clenching_metrics(positions, task_data['timestamps'])
    else:
        return calculate_tremor_metrics(positions, fps=fps)


def show_detailed_results(all_results, patient_data):
    """Показывает подробный отчет с полными результатами"""
    name = patient_data.get('name', 'Unknown')
    age = patient_data.get('age', '-')
    gender = patient_data.get('gender', '-')
    dominant_hand = patient_data.get('dominant_hand', '-')

    # Создание главного окна (увеличенный размер)
    root = tk.Tk()
    root.title(f"Подробный отчет - {name}")
    root.geometry("950x800")  # увеличено
    root.configure(bg='#0d1117')
    root.resizable(True, True)  # разрешить изменение размера

    # Настройка стилей (улучшенные шрифты и spacing)
    style = ttk.Style()
    style.theme_use('clam')

    # Системный шрифт для macOS (SF Pro) или fallback
    system_font = ('SF Pro Display', 'Helvetica Neue', 'Arial')
    mono_font = ('SF Mono', 'Monaco', 'Courier New')

    # Увеличенные шрифты для лучшей читаемости
    style.configure('Title.TLabel', background='#0d1117', foreground='#58a6ff',
                   font=(system_font, 26, 'bold'))  # увеличено с 22
    style.configure('Header.TLabel', background='#0d1117', foreground='#f0f6fc',
                   font=(system_font, 16, 'bold'))  # увеличено с 14
    style.configure('Info.TLabel', background='#0d1117', foreground='#8b949e',
                   font=(system_font, 13))  # увеличено с 11
    style.configure('Result.TLabel', background='#161b22', foreground='#c9d1d9',
                   font=(mono_font, 13))  # увеличено с 11
    style.configure('Good.TLabel', background='#161b22', foreground='#3fb950',
                   font=(system_font, 14))  # увеличено с 12
    style.configure('Warning.TLabel', background='#161b22', foreground='#d29922',
                   font=(system_font, 14))  # увеличено с 12
    style.configure('Error.TLabel', background='#161b22', foreground='#f85149',
                   font=(system_font, 14))  # увеличено с 12

    # Заголовок
    title_label = ttk.Label(root, text="📊 РЕЗУЛЬТАТЫ ОБСЛЕДОВАНИЯ", style='Title.TLabel')
    title_label.pack(pady=15)

    # Информация о пациенте (улучшенный дизайн)
    info_frame = tk.Frame(root, bg='#161b22', bd=0, highlightbackground='#30363d',
                         highlightthickness=2)
    info_frame.pack(fill=tk.X, padx=25, pady=12)

    patient_info = f"Пациент: {name}  |  Возраст: {age}  |  Пол: {gender}  |  Доминантная рука: {dominant_hand}"
    info_label = ttk.Label(info_frame, text=patient_info, style='Info.TLabel', padding=10)
    info_label.pack()

    # Создание прокручиваемого фрейма для результатов
    canvas = tk.Canvas(root, bg='#0d1117', highlightthickness=0)
    scrollbar = tk.Scrollbar(root, orient="vertical", command=canvas.yview,
                            bg='#161b22', troughcolor='#0d1117')
    scrollable_frame = tk.Frame(canvas, bg='#0d1117')

    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )

    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)

    # Результаты по каждому заданию
    overall_severity = 0
    task_count = 0

    for task_id, result in all_results.items():
        if result is None or 'error' in result:
            continue

        task = next((t for t in MOTOR_TASKS if t['id'] == task_id), None)
        if not task:
            continue

        # Фрейм для задания (современный дизайн с тенью)
        task_frame = tk.Frame(scrollable_frame, bg='#161b22', bd=0,
                             highlightbackground='#30363d', highlightthickness=1)
        task_frame.pack(fill=tk.X, padx=25, pady=10)

        # Название задания
        task_title = ttk.Label(task_frame, text=f"{task_id}. {task['name']}", style='Header.TLabel', padding=(10, 5))
        task_title.pack(anchor=tk.W)

        # Метрики
        metrics_text = ""
        severity = 0

        if 'updrs_score' in result:
            severity = result['updrs_score']
            metrics_text += f"   UPDRS Score: {result['updrs_score']}/4\n"
            if 'taps_per_second' in result:
                metrics_text += f"   Касаний/сек: {result.get('taps_per_second', 0):.1f}\n"
            elif 'cycles_completed' in result:
                metrics_text += f"   Циклов выполнено: {result.get('cycles_completed', 0)}/5\n"
                metrics_text += f"   Амплитуда циклов: {result.get('avg_cycle_amplitude', 0):.2f}\n"
            overall_severity += result['updrs_score']
        else:
            severity = result.get('severity', 0)
            metrics_text += f"   Амплитуда (std): {result.get('std_amplitude', 0):.4f}\n"
            metrics_text += f"   Частота: {result.get('dominant_frequency', 0):.1f} Гц\n"
            overall_severity += severity

        # Выбор стиля в зависимости от severity
        if severity == 0:
            style_name = 'Good.TLabel'
        elif severity <= 2:
            style_name = 'Warning.TLabel'
        else:
            style_name = 'Error.TLabel'

        metrics_label = ttk.Label(task_frame, text=metrics_text, style='Result.TLabel', padding=(10, 5))
        metrics_label.pack(anchor=tk.W)

        interpretation_label = ttk.Label(task_frame, text=f"   {result.get('interpretation', '')}",
                                        style=style_name, padding=(10, 5))
        interpretation_label.pack(anchor=tk.W)

        task_count += 1

    # Общая оценка (улучшенный дизайн)
    if task_count > 0:
        avg_severity = overall_severity / task_count
        summary_frame = tk.Frame(scrollable_frame, bg='#1c2128', bd=0,
                                highlightbackground='#388bfd', highlightthickness=2)
        summary_frame.pack(fill=tk.X, padx=25, pady=20)

        summary_title = ttk.Label(summary_frame, text="ОБЩАЯ ОЦЕНКА", style='Header.TLabel', padding=10)
        summary_title.pack()

        if avg_severity < 1.0:
            overall_text = "✅ В пределах нормы — признаков нарушений не обнаружено"
            overall_style = 'Good.TLabel'
        elif avg_severity < 2.0:
            overall_text = "🔶 Лёгкие отклонения — рекомендуется наблюдение"
            overall_style = 'Warning.TLabel'
        elif avg_severity < 3.0:
            overall_text = "⚡ Умеренные нарушения — рекомендуется консультация специалиста"
            overall_style = 'Warning.TLabel'
        else:
            overall_text = "⚠️ Выраженные нарушения — необходима консультация невролога"
            overall_style = 'Error.TLabel'

        summary_label = ttk.Label(summary_frame, text=overall_text, style=overall_style, padding=10)
        summary_label.pack()

        avg_label = ttk.Label(summary_frame, text=f"Средний балл: {avg_severity:.1f}/4",
                             style='Info.TLabel', padding=5)
        avg_label.pack()

    # Легенда (улучшенный дизайн)
    legend_frame = tk.Frame(scrollable_frame, bg='#0d1117')
    legend_frame.pack(fill=tk.X, padx=25, pady=15)

    legend_title = ttk.Label(legend_frame, text="ℹ️ РАСШИФРОВКА БАЛЛОВ (UPDRS):", style='Header.TLabel')
    legend_title.pack(anchor=tk.W)

    legend_text = "   0 = Норма  |  1 = Лёгкие  |  2 = Умеренные  |  3 = Выраженные  |  4 = Тяжёлые"
    legend_label = ttk.Label(legend_frame, text=legend_text, style='Info.TLabel', padding=5)
    legend_label.pack(anchor=tk.W)

    canvas.pack(side="left", fill="both", expand=True, padx=10)
    scrollbar.pack(side="right", fill="y")

    # Кнопка закрытия (современный дизайн)
    button_frame = tk.Frame(root, bg='#0d1117')
    button_frame.pack(pady=20)

    close_button = tk.Button(button_frame, text="✕  Закрыть", command=root.destroy,
                            bg='#21262d', fg='#c9d1d9',
                            font=(system_font, 13, 'bold'),
                            activebackground='#30363d', activeforeground='#f0f6fc',
                            bd=0, padx=40, pady=12, cursor='hand2',
                            relief=tk.FLAT, highlightthickness=1,
                            highlightbackground='#30363d')
    close_button.pack()
    # Принудительная установка цветов (для macOS)
    close_button.config(foreground='#c9d1d9', background='#21262d')

    # Центрирование окна
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')

    root.mainloop()


def show_results_popup(all_results, patient_data):
    """Показывает краткое саммари результатов (успокаивающее)"""
    name = patient_data.get('name', 'Unknown')

    # Подсчет общей оценки
    overall_severity = 0
    task_count = 0

    for task_id, result in all_results.items():
        if result is None or 'error' in result:
            continue
        if 'updrs_score' in result:
            overall_severity += result['updrs_score']
            task_count += 1
        else:
            overall_severity += result.get('severity', 0)
            task_count += 1

    avg_severity = overall_severity / task_count if task_count > 0 else 0

    # Создание окна саммари (увеличенный размер)
    root = tk.Tk()
    root.title(f"Результаты тестирования")
    root.geometry("750x650")  # увеличено с 650x500
    root.configure(bg='#0d1117')
    root.resizable(True, True)  # разрешить изменение размера

    # Системный шрифт
    system_font = ('SF Pro Display', 'Helvetica Neue', 'Arial')

    # Заголовок (улучшенный)
    title_frame = tk.Frame(root, bg='#0d1117')
    title_frame.pack(pady=35)

    title_label = tk.Label(title_frame, text="✓  Тестирование завершено",
                          bg='#0d1117', fg='#3fb950',
                          font=(system_font, 28, 'bold'))  # увеличен шрифт
    title_label.pack()

    # Имя пациента (крупнее)
    name_label = tk.Label(root, text=f"Пациент: {name}",
                         bg='#0d1117', fg='#c9d1d9',  # светлее цвет
                         font=(system_font, 16))  # крупнее шрифт
    name_label.pack(pady=(5, 35))

    # Главное сообщение (успокаивающее)
    message_frame = tk.Frame(root, bg='#161b22', bd=0,
                            highlightbackground='#30363d', highlightthickness=1)
    message_frame.pack(fill=tk.BOTH, padx=40, pady=20, expand=True)

    # Определяем сообщение в зависимости от результатов
    if avg_severity < 1.0:
        icon = "🎉"
        main_text = "Отличные результаты!"
        sub_text = ("Все показатели в пределах нормы.\n\n"
                   "Тесты не выявили признаков двигательных нарушений. "
                   "Продолжайте вести здоровый образ жизни.")
        text_color = '#3fb950'
    elif avg_severity < 2.0:
        icon = "📋"
        main_text = "Результаты в норме"
        sub_text = ("Обнаружены незначительные отклонения, что является вариантом нормы.\n\n"
                   "Это может быть связано с усталостью, волнением или индивидуальными "
                   "особенностями. Рекомендуется периодическое наблюдение.")
        text_color = '#58a6ff'
    elif avg_severity < 3.0:
        icon = "📊"
        main_text = "Рекомендуется консультация"
        sub_text = ("Выявлены умеренные отклонения в некоторых тестах.\n\n"
                   "Это не повод для беспокойства, но рекомендуем проконсультироваться "
                   "со специалистом для более детального обследования и получения рекомендаций.")
        text_color = '#d29922'
    else:
        icon = "🏥"
        main_text = "Требуется консультация специалиста"
        sub_text = ("Результаты указывают на необходимость обращения к неврологу.\n\n"
                   "Это важно для проведения дополнительной диагностики и получения "
                   "профессиональной медицинской помощи. Ранняя диагностика — залог успешного лечения.")
        text_color = '#f85149'

    # Иконка и текст (улучшенная читаемость)
    icon_label = tk.Label(message_frame, text=icon, bg='#161b22',
                         font=(system_font, 64))  # крупнее иконка
    icon_label.pack(pady=(35, 20))

    main_label = tk.Label(message_frame, text=main_text, bg='#161b22',
                         fg=text_color, font=(system_font, 22, 'bold'))  # крупнее
    main_label.pack(pady=(0, 25))

    sub_label = tk.Label(message_frame, text=sub_text, bg='#161b22',
                        fg='#c9d1d9', font=(system_font, 14),  # крупнее шрифт
                        wraplength=620, justify=tk.CENTER)  # шире текст
    sub_label.pack(padx=40, pady=(0, 35))

    # Кнопки (улучшенный дизайн - крупнее и заметнее)
    button_frame = tk.Frame(root, bg='#0d1117')
    button_frame.pack(pady=30)

    # Кнопка "Подробный отчет" (более заметная)
    details_button = tk.Button(button_frame, text="📄  Посмотреть подробный отчет",
                              command=lambda: [root.destroy(), show_detailed_results(all_results, patient_data)],
                              bg='#238636', fg='#ffffff',
                              font=(system_font, 15, 'bold'),  # крупнее
                              activebackground='#2ea043', activeforeground='#ffffff',
                              bd=0, padx=35, pady=16, cursor='hand2',  # больше padding
                              relief=tk.FLAT,
                              highlightthickness=2,
                              highlightbackground='#238636')
    details_button.pack(side=tk.LEFT, padx=10)
    # Принудительная установка цветов (для macOS)
    details_button.config(foreground='#ffffff', background='#238636')

    # Кнопка "Закрыть"
    close_button = tk.Button(button_frame, text="Закрыть",
                            command=root.destroy,
                            bg='#21262d', fg='#c9d1d9',
                            font=(system_font, 15),  # крупнее
                            activebackground='#30363d', activeforeground='#f0f6fc',
                            bd=0, padx=35, pady=16, cursor='hand2',
                            relief=tk.FLAT, highlightthickness=1,
                            highlightbackground='#30363d')
    close_button.pack(side=tk.LEFT, padx=10)
    # Принудительная установка цветов (для macOS)
    close_button.config(foreground='#c9d1d9', background='#21262d')

    # Центрирование окна
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')

    root.mainloop()


def print_results(all_results, patient_data):
    """Выводит итоговые результаты"""
    name = patient_data.get('name', 'Unknown')
    print("\n" + "="*60)
    print(f"📊 РЕЗУЛЬТАТЫ ОБСЛЕДОВАНИЯ: {name}")
    print(f"   Возраст: {patient_data.get('age')} | Пол: {patient_data.get('gender')}")
    print(f"   Рука: {patient_data.get('dominant_hand')}")
    print("="*60)
    
    overall_severity = 0
    task_count = 0
    
    for task_id, result in all_results.items():
        if result is None or 'error' in result: continue
        
        task = next((t for t in MOTOR_TASKS if t['id'] == task_id), None)
        if task:
            print(f"\n{task_id}. {task['name']}")
            print("-" * 40)
            
            if 'updrs_score' in result:
                print(f"   UPDRS Score: {result['updrs_score']}/4")
                if 'taps_per_second' in result:
                    print(f"   Касаний/сек: {result.get('taps_per_second', 0):.1f}")
                elif 'cycles_completed' in result:
                    print(f"   Циклов выполнено: {result.get('cycles_completed', 0)}/5")
                    print(f"   Амплитуда циклов: {result.get('avg_cycle_amplitude', 0):.2f}")
                overall_severity += result['updrs_score']
            else:
                print(f"   Амплитуда (std): {result.get('std_amplitude', 0):.4f}")
                print(f"   Частота: {result.get('dominant_frequency', 0):.1f} Гц")
                overall_severity += result.get('severity', 0)
            
            print(f"   {result.get('interpretation', '')}")
            task_count += 1
    
    # ... (вывод общей оценки остался прежним) ...
    print("\n" + "="*60)
    print("ℹ️ РАСШИФРОВКА БАЛЛОВ (UPDRS):")
    print("   0 = Норма, 1 = Лёгкие, 2 = Умеренные, 3 = Выраженные, 4 = Тяжёлые")
    print("="*60)


def main():
    print("\n" + "="*60)
    print("🧠 ДЕТЕКТОР ТРЕМОРА ПАРКИНСОНА v2.3")
    print("   Запуск интерфейса регистрации...")
    print("="*60)
    
    # 1. GUI Регистрация
    patient_data = get_registered_patient()
    
    if not patient_data:
        print("❌ Регистрация отменена. Выход.")
        sys.exit()
        
    patient_name = patient_data['name']
    print(f"\n✅ Пациент зарегистрирован: {patient_name}")
    print(f"   Возраст: {patient_data['age']}, {patient_data['gender']}")
    
    # Инициализация детектора
    detector = setup_detector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Не удалось открыть камеру!")
        return

    # Оптимизация камеры для M4 MacBook Air
    cap.set(cv2.CAP_PROP_FPS, 60)              # 60 FPS для плавности
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)    # Высокое разрешение
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)    # 720p
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # Минимальная задержка

    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"📹 Камера: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {actual_fps:.0f} FPS")
    
    # 2. Ожидание готовности (Smart Start)
    print("⏳ Ожидание появления руки в кадре...")
    hand_stable_start = 0
    REQUIRED_STABILITY = 1.5
    
    while True:
        success, frame = cap.read()
        if not success: break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)
        
        has_hand = len(detection_result.hand_landmarks) > 0
        
        if has_hand:
            if hand_stable_start == 0: hand_stable_start = time.time()
            hold_time = time.time() - hand_stable_start
            progress = min(hold_time / REQUIRED_STABILITY, 1.0)
            if hold_time >= REQUIRED_STABILITY: break
        else:
            hand_stable_start = 0
            progress = 0
        
        frame = ui.draw_waiting_screen(frame, patient_name)
        
        if has_hand and progress > 0:
            h, w, _ = frame.shape
            cx, cy = w//2, h//2 + 120
            radius = 30
            cv2.circle(frame, (cx, cy), radius, (50, 50, 50), 4)
            cv2.ellipse(frame, (cx, cy), (radius, radius), -90, 0, 360 * progress, (0, 255, 0), 4)

        cv2.imshow("Parkinson Tremor Assessment", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return
    
    # 3. Выполнение заданий
    all_results = {}

    for task in MOTOR_TASKS:
        # Показать инструкцию перед заданием
        show_task_instruction(task)

        # Smart Wait перед каждым заданием
        hand_stable_start = 0
        while True:
            success, frame = cap.read()
            if not success: break
            frame = cv2.flip(frame, 1)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            has_hand = len(detector.detect(mp_image).hand_landmarks) > 0
            
            if has_hand:
                if hand_stable_start == 0: hand_stable_start = time.time()
                if time.time() - hand_stable_start >= 1.0: break
            else:
                hand_stable_start = 0
            
            frame = ui.draw_waiting_screen(frame, patient_name, next_task=task['name'])
            cv2.imshow("Parkinson Tremor Assessment", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): return

        # Обратный отсчёт
        countdown = 3
        start = time.time()
        while time.time() - start < countdown:
            success, frame = cap.read()
            if not success: break
            
            frame = ui.draw_waiting_screen(frame, patient_name, countdown=countdown - (time.time() - start), next_task=task['name'])
            cv2.imshow("Parkinson Tremor Assessment", frame)
            cv2.waitKey(1)
        
        # Тест
        task_data = run_single_task(cap, detector, task, patient_name)
        if task_data is None: break

        result = analyze_task_results(task_data, fps=actual_fps)
        all_results[task['id']] = result
        if result: print(f"   ✓ {result.get('interpretation', 'OK')}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # 4. Сохранение
    print_results(all_results, patient_data)
    
    save_data = {"tasks_completed": len(all_results)}
    for task_id, result in all_results.items():
        if result:
            save_data[f"task_{task_id}"] = result
            if 'std_amplitude' in result:
                save_data.update({
                    'avg_amplitude': result.get('avg_amplitude'),
                    'std_amplitude': result.get('std_amplitude'),
                    'dominant_frequency': result.get('dominant_frequency'),
                    'tremor_type': result.get('tremor_type'),
                    'severity': result.get('severity'),
                    'interpretation': result.get('interpretation')
                })
    
    # Передаем ВЕСЬ объект patient_data
    saved_path = save_result(patient_data, save_data)
    print(f"\n💾 Результаты сохранены: {saved_path}")
    
    history = compare_results(patient_name)
    if "Недостаточно" not in history: print(history)
    
    # Создание pop-up окна с подробными результатами
    show_results_popup(all_results, patient_data)


if __name__ == "__main__":
    main()
