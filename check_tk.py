
import tkinter
print("Tkinter is available!")
try:
    import customtkinter
    print("CustomTkinter is available!")
except ImportError:
    print("CustomTkinter is MISSING")
