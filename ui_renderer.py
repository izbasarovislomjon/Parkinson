"""
Модуль отрисовки UI для детектора тремора
Стиль: Medical Tech AI
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class UIRenderer:
    def __init__(self):
        # Палитра цветов (Medical Tech)
        self.colors = {
            "bg_dark": (10, 20, 30, 220),       # Полупрозрачный тёмный фон
            "accent": (0, 229, 255),            # Cyan (#00E5FF)
            "text_primary": (255, 255, 255),    # Белый
            "text_secondary": (176, 190, 197),  # Светло-серый
            "success": (0, 230, 118),           # Зелёный
            "warning": (255, 215, 0),           # Золотой
            "error": (255, 82, 82),             # Красный
            "hand_connect": (0, 229, 255),      # Цвет линий руки
            "hand_point": (255, 255, 255)       # Цвет точек руки
        }
        
        # Шрифты будут загружены при первом использовании
        self.fonts = {}
    
    def _get_font(self, size):
        """Возвращает шрифт указанного размера"""
        if size not in self.fonts:
            try:
                # Пробуем найти хорошие системные шрифты
                font_paths = [
                    "Arial Bold.ttf",
                    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                    "/Library/Fonts/Arial Bold.ttf",
                    "Arial.ttf",
                    "/System/Library/Fonts/Supplemental/Arial.ttf"
                ]
                font = None
                for path in font_paths:
                    try:
                        font = ImageFont.truetype(path, size)
                        break
                    except IOError:
                        continue
                
                if font is None:
                    font = ImageFont.load_default()
                
                self.fonts[size] = font
            except Exception:
                self.fonts[size] = ImageFont.load_default()
        
        return self.fonts[size]

    def _draw_rounded_rect(self, draw, xy, color, radius=15):
        """Рисует прямоугольник с закругленными углами"""
        x1, y1, x2, y2 = xy
        draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=color)

    def draw_hand_landmarks(self, frame, hand_landmarks, connections):
        """Рисует красивый скелет руки"""
        h, w, _ = frame.shape
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil, 'RGBA')
        
        # Рисуем соединения (толстые полупрозрачные линии)
        for connection in connections:
            start_idx, end_idx = connection
            start = hand_landmarks[start_idx]
            end = hand_landmarks[end_idx]
            
            p1 = (int(start.x * w), int(start.y * h))
            p2 = (int(end.x * w), int(end.y * h))
            
            # Эффект свечения: толстая полупрозрачная линия + тонкая яркая
            draw.line([p1, p2], fill=self.colors["accent"] + (100,), width=6)
            draw.line([p1, p2], fill=self.colors["accent"] + (255,), width=2)
        
        # Рисуем точки (суставы)
        for landmark in hand_landmarks:
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            r = 6  # Радиус точки
            
            # Внешний круг (свечение)
            draw.ellipse([cx-r-2, cy-r-2, cx+r+2, cy+r+2], fill=self.colors["accent"] + (100,))
            # Внутренний круг (белый)
            draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=self.colors["hand_point"] + (255,))
            
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def draw_overlay(self, frame, task, remaining_time, patient_name, samples):
        """Рисует основной интерфейс"""
        h, w, _ = frame.shape
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil, 'RGBA')
        
        # ==========================================
        # Верхняя панель (Заголовок задания)
        # ==========================================
        panel_h = 160
        self._draw_rounded_rect(draw, [20, 20, w-20, panel_h], self.colors["bg_dark"])
        
        # Номер задания (акцентный круг)
        draw.ellipse([40, 40, 100, 100], fill=self.colors["accent"])
        text_id = str(task['id'])
        font_id = self._get_font(40)
        # Центрирование текста
        bbox = draw.textbbox((0, 0), text_id, font=font_id)
        tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
        draw.text((70 - tw/2, 70 - th/2 - 4), text_id, font=font_id, fill=(0, 0, 0))
        
        # Название задания (УВЕЛИЧЕНО)
        font_title = self._get_font(48)
        draw.text((120, 40), task['name'], font=font_title, fill=self.colors["text_primary"])
        
        # Инструкция (УВЕЛИЧЕНО)
        font_instr = self._get_font(32)
        instruction_lines = task['instruction'].split('\n')
        y_off = 100
        for line in instruction_lines:
            draw.text((120, y_off), line.strip(), font=font_instr, fill=self.colors["text_secondary"])
            y_off += 40
            
        # ==========================================
        # Нижняя панель (Таймер и статус)
        # ==========================================
        bottom_h = 100
        self._draw_rounded_rect(draw, [20, h-bottom_h-20, w-20, h-20], self.colors["bg_dark"])
        
        # Прогресс бар (линия сверху нижней панели)
        progress = remaining_time / task['duration']
        bar_w = w - 80
        bar_x = 40
        bar_y = h - bottom_h + 10
        
        # Фон бара
        draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + 6], fill=(255, 255, 255, 50))
        # Активный бар
        color_bar = self.colors["success"] if progress > 0.2 else self.colors["error"]
        draw.rectangle([bar_x, bar_y, bar_x + (bar_w * progress), bar_y + 6], fill=color_bar)
        
        # Таймер (крупно)
        font_timer = self._get_font(40)
        timer_text = f"{remaining_time:.1f} сек"
        draw.text((40, h-90), timer_text, font=font_timer, fill=color_bar)
        
        # Имя пациента и сэмплы (справа)
        font_info = self._get_font(20)
        draw.text((w-300, h-90), f"Пациент: {patient_name}", font=font_info, fill=self.colors["text_secondary"])
        draw.text((w-300, h-60), f"Точек собрано: {samples}", font=font_info, fill=self.colors["text_secondary"])
        
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def draw_waiting_screen(self, frame, patient_name, countdown=None, next_task=None):
        """Экран ожидания / подготовки"""
        h, w, _ = frame.shape
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil, 'RGBA')
        
        # Затемнение фона
        draw.rectangle([0, 0, w, h], fill=(0, 0, 0, 150))
        
        # Центральная панель
        cx, cy = w//2, h//2
        panel_w, panel_h = 600, 300
        self._draw_rounded_rect(draw, [cx - panel_w//2, cy - panel_h//2, cx + panel_w//2, cy + panel_h//2], 
                              self.colors["bg_dark"], radius=30)
        
        if countdown is not None:
            # Обратный отсчёт
            draw.text((cx-120, cy-120), "Приготовьтесь!", font=self._get_font(48), fill=self.colors["text_primary"])
            
            if next_task:
                draw.text((cx-250, cy-50), next_task, font=self._get_font(36), fill=self.colors["accent"])
            
            # Огромная цифра
            font_big = self._get_font(140)
            text = str(int(countdown) + 1)
            bbox = draw.textbbox((0, 0), text, font=font_big)
            tw = bbox[2] - bbox[0]
            draw.text((cx - tw//2, cy + 30), text, font=font_big, fill=self.colors["success"])
            
        else:
            # Экран приветствия или ожидания руки
            draw.text((cx-220, cy-100), "Детектор Тремора", font=self._get_font(48), fill=self.colors["accent"])
            draw.text((cx-150, cy-20), f"Пациент: {patient_name}", font=self._get_font(32), fill=self.colors["text_primary"])
            
            # Инструкция с ожиданием руки
            font_instr = self._get_font(28)
            draw.text((cx-230, cy+60), "Покажите руку камере для старта", font=font_instr, fill=self.colors["warning"]) 
            # (Логика отрисовки "Нажмите ПРОБЕЛ" будет заменена на "Покажите руку" в parkin.py, но здесь мы подготавливаем базу)
        
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

