"""
Модуль формы регистрации пациента (GUI)
Использует customtkinter для современного интерфейса
"""

import customtkinter as ctk
from PIL import Image
import os

# Настройка темы
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")  # Соответствует Medical Cyan

class RegistrationApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("NeuroLab - Регистрация Пациента")
        self.geometry("500x650")
        self.resizable(False, False)
        
        # Данные пациента (будут доступны после заполнения)
        self.patient_data = None
        
        # === Логотип и Заголовок ===
        self.header_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.header_frame.pack(pady=20)
        
        self.lbl_title = ctk.CTkLabel(self.header_frame, text="Детектор Тремора", 
                                      font=("Roboto Medium", 24))
        self.lbl_title.pack()
        
        self.lbl_subtitle = ctk.CTkLabel(self.header_frame, text="Регистрация нового обследования", 
                                         font=("Roboto", 14), text_color="gray")
        self.lbl_subtitle.pack()

        # === Основная форма ===
        self.form_frame = ctk.CTkFrame(self)
        self.form_frame.pack(pady=10, padx=40, fill="both", expand=True)

        # 1. Имя
        self.lbl_name = ctk.CTkLabel(self.form_frame, text="ФИО Пациента:", font=("Roboto", 14))
        self.lbl_name.pack(pady=(20, 5), padx=20, anchor="w")
        
        self.entry_name = ctk.CTkEntry(self.form_frame, placeholder_text="Введите имя")
        self.entry_name.pack(pady=5, padx=20, fill="x")

        # 2. Возраст
        self.lbl_age = ctk.CTkLabel(self.form_frame, text="Возраст:", font=("Roboto", 14))
        self.lbl_age.pack(pady=(15, 5), padx=20, anchor="w")
        
        self.entry_age = ctk.CTkEntry(self.form_frame, placeholder_text="Полных лет")
        self.entry_age.pack(pady=5, padx=20, fill="x")

        # 3. Пол
        self.lbl_gender = ctk.CTkLabel(self.form_frame, text="Пол:", font=("Roboto", 14))
        self.lbl_gender.pack(pady=(15, 5), padx=20, anchor="w")
        
        self.gender_var = ctk.StringVar(value="Мужской")
        self.seg_gender = ctk.CTkSegmentedButton(self.form_frame, values=["Мужской", "Женский"],
                                                 variable=self.gender_var)
        self.seg_gender.pack(pady=5, padx=20, fill="x")

        # 4. Ведущая рука
        self.lbl_hand = ctk.CTkLabel(self.form_frame, text="Ведущая рука:", font=("Roboto", 14))
        self.lbl_hand.pack(pady=(15, 5), padx=20, anchor="w")
        
        self.hand_var = ctk.StringVar(value="Правая")
        self.seg_hand = ctk.CTkSegmentedButton(self.form_frame, values=["Правая", "Левая", "Обе"],
                                               variable=self.hand_var)
        self.seg_hand.pack(pady=5, padx=20, fill="x")

        # 5. Согласие
        self.check_var = ctk.StringVar(value="off")
        self.checkbox = ctk.CTkCheckBox(self.form_frame, text="Я согласен на обработку данных",
                                        command=self.check_form, variable=self.check_var, onvalue="on", offvalue="off")
        self.checkbox.pack(pady=30, padx=20, anchor="w")

        # === Кнопки ===
        self.btn_start = ctk.CTkButton(self, text="НАЧАТЬ ТЕСТ", font=("Roboto Bold", 16),
                                       height=50, fg_color="gray", state="disabled",
                                       command=self.start_test)
        self.btn_start.pack(pady=20, padx=40, fill="x")
        
        # Биндим проверку полей на ввод
        self.entry_name.bind("<KeyRelease>", lambda event: self.check_form())
        self.entry_age.bind("<KeyRelease>", lambda event: self.check_form())

    def check_form(self):
        """Проверяет заполнение всех полей"""
        name = self.entry_name.get().strip()
        age = self.entry_age.get().strip()
        is_agreed = self.check_var.get() == "on"
        
        # Простая валидация возраста
        is_age_valid = age.isdigit() and 5 <= int(age) <= 120
        
        if name and is_age_valid and is_agreed:
            self.btn_start.configure(state="normal", fg_color="#1f538d") # Blue accent
        else:
            self.btn_start.configure(state="disabled", fg_color="gray")

    def start_test(self):
        """Собирает данные и закрывает форму"""
        self.patient_data = {
            "name": self.entry_name.get().strip(),
            "age": int(self.entry_age.get().strip()),
            "gender": self.gender_var.get(),
            "dominant_hand": self.hand_var.get()
        }
        self.destroy()

def get_registered_patient():
    """Запускает окно регистрации и возвращает данные"""
    app = RegistrationApp()
    app.mainloop()
    return app.patient_data

if __name__ == "__main__":
    # Тест формы отдельно
    data = get_registered_patient()
    print("Полученные данные:", data)
