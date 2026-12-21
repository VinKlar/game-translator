import ctypes
from difflib import SequenceMatcher
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import os
import queue
import re
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

PRESETS_PATH = Path(__file__).resolve().parent / 'presets.json'

# Coordinates from Tk and screenshots must use physical pixels on high-DPI screens.
try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass


def split_text(text, tokenizer, max_tokens=96):
    """Split long OCR output without silently discarding words."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])', text.strip())
    chunks = []
    for sentence in sentences:
        words = sentence.split()
        current = []
        for word in words:
            candidate = ' '.join(current + [word])
            if current and len(tokenizer.encode(candidate)) > max_tokens:
                chunks.append(' '.join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            chunks.append(' '.join(current))
    return chunks


def ordered_ocr_text(result):
    """Group nearby boxes into lines before reading from left to right."""
    lines = []
    boxes = []
    for box, text, *_ in result or []:
        if not text.strip():
            continue
        ys = [point[1] for point in box]
        xs = [point[0] for point in box]
        boxes.append((sum(ys) / len(ys), min(xs), max(1, max(ys) - min(ys)), text.strip()))
    for center, x, height, text in sorted(boxes):
        line = next((line for line in lines if abs(line['center'] - center) <= max(line['height'], height) * 0.6), None)
        if line is None:
            line = {'center': center, 'height': height, 'items': []}
            lines.append(line)
        line['items'].append((x, text))
    return ' '.join(text for line in sorted(lines, key=lambda item: item['center']) for _, text in sorted(line['items']))


def same_dialogue(previous, current):
    if not previous or not current:
        return False
    def normalize(value):
        return ' '.join(value.casefold().split())
    old_name, old_text = map(normalize, previous)
    new_name, new_text = map(normalize, current)
    if old_name and new_name and old_name != new_name:
        return False
    if old_text == new_text:
        return True
    return min(len(old_text), len(new_text)) >= 30 and SequenceMatcher(None, old_text, new_text, autojunk=False).ratio() >= 0.97


def worker(device, ocr_device, messages, commands):
    try:
        import numpy as np
        import mss
        import cv2
        from transformers import MarianMTModel, MarianTokenizer
        import torch
        from rapidocr_onnxruntime import RapidOCR
        import onnxruntime as ort

        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        if (device == 'cuda' or ocr_device == 'cuda') and not torch.cuda.is_available():
            raise RuntimeError('Видеокарта CUDA недоступна. Закройте приложение и запустите install_gpu.bat; проверьте драйвер NVIDIA.')
        if ocr_device == 'cuda' and 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('GPU для распознавания недоступен. Закройте приложение и запустите install_gpu.bat для установки ONNX Runtime GPU.')
        name = 'Helsinki-NLP/opus-mt-en-ru'
        def load_ocr():
            gpu = ocr_device == 'cuda'
            result = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1, det_use_cuda=gpu, cls_use_cuda=gpu, rec_use_cuda=gpu)
            if gpu:
                sessions = (result.text_det.infer.session, result.text_cls.infer.session, result.text_rec.session.session)
                if any(not s.get_providers() or s.get_providers()[0] != 'CUDAExecutionProvider' for s in sessions):
                    raise RuntimeError('Не удалось запустить все модели OCR на GPU. Проверьте установку CUDA и install_gpu.bat.')
            return result
        def load_translation():
            try:
                tokenizer = MarianTokenizer.from_pretrained(name, local_files_only=True)
                model = MarianMTModel.from_pretrained(name, local_files_only=True)
            except OSError:
                tokenizer = MarianTokenizer.from_pretrained(name)
                model = MarianMTModel.from_pretrained(name)
            return tokenizer, model.to(device).eval()
        with ThreadPoolExecutor(max_workers=2) as pool:
            ocr_future = pool.submit(load_ocr)
            translation_future = pool.submit(load_translation)
            ocr = ocr_future.result()
            tokenizer, model = translation_future.result()
        device_label = f"OCR: {'GPU' if ocr_device == 'cuda' else 'CPU'}, перевод: {'GPU' if device == 'cuda' else 'CPU'}"
        last = None
        name_cache = {}
        active = False
        pending = False
        generation = 0
        next_capture = 0
        suspended = False
        temporary = None
        blank_count = 0
        with mss.mss() as capture:
            while True:
                try:
                    command = commands.get(timeout=0.1)
                    while True:
                        action = command[0]
                        if action == 'start':
                            _, rect, name_rect, mode, interval, generation, save_dialogue = command
                            active, pending, last = True, True, None
                            messages.put(('status', generation, f'Перевод включён ({device_label}). F9 — остановить.'))
                        elif action == 'pause':
                            active, pending = False, False
                        elif action == 'capture' and active:
                            pending = True
                        elif action == 'suspend':
                            suspended = True
                        elif action == 'resume':
                            suspended = False
                        elif action == 'temporary':
                            temporary = (command[1], command[2])
                            suspended = False
                        try:
                            command = commands.get_nowait()
                        except queue.Empty:
                            break
                except queue.Empty:
                    pass
                if suspended or (not temporary and (not active or not (pending or (mode == 'auto' and time.monotonic() >= next_capture)))):
                    continue
                is_temporary = temporary is not None
                if is_temporary:
                    capture_rect, result_generation = temporary
                    temporary = None
                    capture_name = None
                else:
                    pending = False
                    capture_rect, capture_name, result_generation = rect, name_rect, generation
                # Grab both areas in one frame so the speaker and dialogue match.
                areas = [capture_rect] + ([capture_name] if capture_name else [])
                left = min(area['left'] for area in areas)
                top = min(area['top'] for area in areas)
                right = max(area['left'] + area['width'] for area in areas)
                bottom = max(area['top'] + area['height'] for area in areas)
                frame = np.array(capture.grab({'left': left, 'top': top, 'width': right-left, 'height': bottom-top}))[:, :, :3].copy()
                def read_area(area):
                    x, y = area['left'] - left, area['top'] - top
                    result, _ = ocr(frame[y:y+area['height'], x:x+area['width']].copy())
                    return ordered_ocr_text(result)
                original = read_area(capture_rect)
                speaker = read_area(capture_name) if capture_name else ''
                current = (speaker, original)
                if not original and not is_temporary:
                    blank_count += 1
                    if blank_count >= 3:
                        last = None
                elif not is_temporary:
                    blank_count = 0
                if original and (is_temporary or not same_dialogue(last, current)):
                    if not is_temporary:
                        last = current
                    translated_speaker = ''
                    if speaker:
                        if speaker not in name_cache:
                            name_tokens = tokenizer(speaker, return_tensors='pt', truncation=True, max_length=96).to(device)
                            with torch.inference_mode():
                                name_output = model.generate(**name_tokens, max_new_tokens=64, no_repeat_ngram_size=3)
                            name_cache[speaker] = tokenizer.decode(name_output[0], skip_special_tokens=True)
                        translated_speaker = name_cache[speaker]
                    parts = split_text(original, tokenizer)
                    output = []
                    for index, part in enumerate(parts, 1):
                        messages.put(('status', result_generation, f'Перевод фрагмента {index} из {len(parts)}. F9 — остановить.'))
                        tokens = tokenizer(part, return_tensors='pt', truncation=False).to(device)
                        with torch.inference_mode():
                            translated = model.generate(**tokens, max_new_tokens=192, no_repeat_ngram_size=3)
                        output.append(tokenizer.decode(translated[0], skip_special_tokens=True))
                        messages.put(('translation', result_generation, (original, ' '.join(output))))
                    if not is_temporary and save_dialogue:
                        messages.put(('dialogue', generation, (speaker, translated_speaker, original, ' '.join(output))))
                if is_temporary:
                    messages.put(('temporary_done', result_generation, bool(original)))
                else:
                    messages.put(('status', generation, f'Перевод включён ({device_label}). F9 — остановить; F10 — снимок.'))
                next_capture = time.monotonic() + interval
    except Exception as exc:
        messages.put(('error', None, f'{type(exc).__name__}: {exc}'))


class App:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.messages = None
        self.commands = None
        self.active = False
        self.generation = 0
        self.loaded_device = None
        self.loaded_ocr_device = None
        self.last_rect = None
        self.name_rect = None
        self.dialog_rect = None
        self.dialog_name_rect = None
        self.regular_rect = None
        self.active_view = 'Диалоги'
        self.select_target = 'text'
        self.current_preset = ''
        self.presets = {}
        self.history = []
        self.load_presets()
        self.selector = None
        self.temporary_pending = False
        self.previous_window = None
        self.hotkeys = queue.Queue()
        root.title('Игровой переводчик')
        root.geometry('1040x690')
        root.minsize(950, 500)
        root.protocol('WM_DELETE_WINDOW', self.close)
        panel = ttk.Frame(root, padding=12)
        panel.pack(fill='both', expand=True)
        buttons = ttk.Frame(panel)
        buttons.pack(fill='x')
        ttk.Button(buttons, text='Разовый перевод (F8)', command=lambda: self.select('temporary')).pack(side='left')
        ttk.Button(buttons, text='Включить / выключить (F9)', command=self.toggle).pack(side='left', padx=8)
        ttk.Label(buttons, text='Перевод:').pack(side='left')
        self.device = tk.StringVar(value='CPU')
        ttk.Combobox(buttons, textvariable=self.device, values=('CPU', 'GPU (NVIDIA)'), state='readonly', width=14).pack(side='left', padx=5)
        ttk.Label(buttons, text='Режим:').pack(side='left')
        self.view_mode = tk.StringVar(value='Диалоги')
        view = ttk.Combobox(buttons, textvariable=self.view_mode, values=('Диалоги', 'Обычный перевод'), state='readonly', width=17)
        view.pack(side='left', padx=5)
        view.bind('<<ComboboxSelected>>', self.switch_view)
        settings = ttk.Frame(panel)
        settings.pack(fill='x', pady=(10, 0))
        ttk.Label(settings, text='Снимки:').pack(side='left')
        self.capture_mode = tk.StringVar(value='Автоматически')
        mode = ttk.Combobox(settings, textvariable=self.capture_mode, values=('Автоматически', 'Вручную'), state='readonly', width=15)
        mode.pack(side='left', padx=5)
        mode.bind('<<ComboboxSelected>>', lambda event: self.apply_settings())
        ttk.Label(settings, text='Интервал, сек:').pack(side='left')
        self.interval = tk.StringVar(value='2')
        interval = ttk.Spinbox(settings, from_=1, to=60, textvariable=self.interval, width=5, command=self.apply_settings)
        interval.pack(side='left', padx=5)
        interval.bind('<Return>', lambda event: self.apply_settings())
        interval.bind('<FocusOut>', lambda event: self.apply_settings())
        ttk.Button(settings, text='Снимок (F10)', command=self.capture_once).pack(side='left', padx=5)
        memory = ttk.Frame(panel)
        memory.pack(fill='x', pady=(8, 0))
        ttk.Label(memory, text='Выгрузка моделей:').pack(side='left')
        self.unload_mode = tk.StringVar(value='Автоматически')
        ttk.Combobox(memory, textvariable=self.unload_mode, values=('Автоматически', 'Вручную'), state='readonly', width=15).pack(side='left', padx=5)
        ttk.Button(memory, text='Выгрузить сейчас', command=self.unload).pack(side='left', padx=5)
        ttk.Button(memory, text='Показать области (F11)', command=self.highlight_areas).pack(side='left', padx=5)
        ttk.Label(memory, text='Распознавание:').pack(side='left', padx=(10, 0))
        self.ocr_device = tk.StringVar(value='CPU')
        ttk.Combobox(memory, textvariable=self.ocr_device, values=('CPU', 'GPU (NVIDIA)'), state='readonly', width=14).pack(side='left', padx=5)
        profiles = ttk.Frame(panel)
        profiles.pack(fill='x', pady=(8, 0))
        ttk.Label(profiles, text='Игра:').pack(side='left')
        self.preset_choice = tk.StringVar(value='')
        self.preset_list = ttk.Combobox(profiles, textvariable=self.preset_choice, values=sorted(self.presets), state='readonly', width=18)
        self.preset_list.pack(side='left', padx=5)
        self.preset_list.bind('<<ComboboxSelected>>', self.choose_preset)
        ttk.Button(profiles, text='Новый', command=self.new_preset).pack(side='left', padx=3)
        ttk.Button(profiles, text='Область имени', command=lambda: self.select('name')).pack(side='left', padx=3)
        ttk.Button(profiles, text='Область текста', command=lambda: self.select('text')).pack(side='left', padx=3)
        ttk.Button(profiles, text='Без имени', command=self.clear_name).pack(side='left', padx=3)
        ttk.Button(profiles, text='Сохранить пресет', command=self.save_preset).pack(side='left', padx=3)
        ttk.Button(profiles, text='Удалить пресет', command=self.delete_preset).pack(side='left', padx=3)
        self.status = tk.StringVar(value='Настройте области диалога. F8 — разовый перевод, F9 — включить/выключить, F11 — показать области.')
        ttk.Label(panel, textvariable=self.status, wraplength=590).pack(fill='x', pady=10)
        tabs = ttk.Notebook(panel)
        tabs.pack(fill='both', expand=True)
        current = ttk.Frame(tabs, padding=6)
        history_tab = ttk.Frame(tabs, padding=6)
        tabs.add(current, text='Текущий перевод')
        tabs.add(history_tab, text='История диалога')
        ttk.Label(current, text='Перевод:').pack(anchor='w')
        self.translated = tk.Text(current, height=6, wrap='word', font=('Segoe UI', 13))
        self.translated.pack(fill='both', expand=True)
        ttk.Label(current, text='Распознанный текст:').pack(anchor='w', pady=(8, 0))
        self.original = tk.Text(current, height=4, wrap='word', font=('Segoe UI', 10))
        self.original.pack(fill='both', expand=True)
        ttk.Button(history_tab, text='Очистить историю', command=self.clear_history).pack(anchor='e')
        history_body = ttk.Frame(history_tab)
        history_body.pack(fill='both', expand=True)
        scrollbar = ttk.Scrollbar(history_body)
        scrollbar.pack(side='right', fill='y')
        self.history_view = tk.Text(history_body, wrap='word', font=('Segoe UI', 11), yscrollcommand=scrollbar.set, state='disabled')
        self.history_view.pack(side='left', fill='both', expand=True)
        scrollbar.config(command=self.history_view.yview)
        threading.Thread(target=self.hotkey_loop, daemon=True).start()
        root.after(100, self.poll)

    def load_presets(self):
        self.presets_error = None
        if not PRESETS_PATH.exists():
            return
        try:
            data = json.loads(PRESETS_PATH.read_text(encoding='utf-8'))
            if not isinstance(data, dict):
                raise ValueError('Ожидался список пресетов')
            self.presets = data
        except (OSError, ValueError) as exc:
            self.presets_error = str(exc)

    def write_presets(self):
        if self.presets_error:
            messagebox.showerror('Ошибка пресетов', f'Не удалось прочитать файл пресетов; запись отключена, чтобы не потерять данные.\n{self.presets_error}')
            return False
        temporary = PRESETS_PATH.with_suffix('.tmp')
        try:
            temporary.write_text(json.dumps(self.presets, ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(temporary, PRESETS_PATH)
            return True
        except OSError as exc:
            messagebox.showerror('Ошибка сохранения', str(exc))
            return False

    def save_preset(self):
        if self.active_view != 'Диалоги':
            messagebox.showinfo('Пресет', 'Выберите режим «Диалоги», чтобы сохранить разметку игры.')
            return
        if not self.last_rect:
            messagebox.showinfo('Пресет', 'Сначала выделите область текста кнопкой «Область текста».')
            return
        name = simpledialog.askstring('Сохранить пресет', 'Название игры:', initialvalue=self.current_preset, parent=self.root)
        if not name or not name.strip():
            return
        name = name.strip()
        if name in self.presets and name != self.current_preset:
            if not messagebox.askyesno('Заменить пресет?', f'Пресет «{name}» уже существует. Заменить его и историю текущей историей?'):
                return
        previous = self.presets.get(name)
        self.presets[name] = {'text': self.last_rect.copy(), 'name': self.name_rect.copy() if self.name_rect else None, 'history': list(self.history)}
        if not self.write_presets():
            if previous is None:
                del self.presets[name]
            else:
                self.presets[name] = previous
            return
        self.current_preset = name
        self.preset_choice.set(name)
        self.preset_list['values'] = sorted(self.presets)
        self.status.set(f'Пресет «{name}» сохранён.')

    def switch_view(self, event=None):
        selected = self.view_mode.get()
        if selected == self.active_view:
            return
        self.stop()
        if self.active_view == 'Диалоги':
            self.dialog_rect, self.dialog_name_rect = self.last_rect, self.name_rect
            self.last_rect, self.name_rect = self.regular_rect, None
        else:
            self.regular_rect = self.last_rect
            self.last_rect, self.name_rect = self.dialog_rect, self.dialog_name_rect
        self.active_view = selected
        self.status.set(f'Режим «{selected}». F9 — запустить области; F8 — разовый перевод.')

    def new_preset(self):
        self.view_mode.set('Диалоги')
        self.switch_view()
        self.stop()
        self.current_preset = ''
        self.preset_choice.set('')
        self.last_rect = None
        self.name_rect = None
        self.history = []
        self.render_history()
        self.status.set('Новый пресет: выделите область имени и область текста, затем сохраните.')

    def choose_preset(self, event=None):
        self.view_mode.set('Диалоги')
        self.switch_view()
        name = self.preset_choice.get()
        preset = self.presets.get(name)
        if not isinstance(preset, dict) or not isinstance(preset.get('text'), dict):
            messagebox.showerror('Ошибка пресета', 'В пресете нет корректной области текста.')
            return
        self.stop()
        self.current_preset = name
        self.last_rect = preset['text'].copy()
        self.name_rect = preset.get('name').copy() if isinstance(preset.get('name'), dict) else None
        self.history = list(preset.get('history', []))
        self.render_history()
        self.status.set(f'Пресет «{name}» выбран. Нажмите F9, чтобы начать.')

    def delete_preset(self):
        name = self.current_preset
        if not name or name not in self.presets:
            return
        if not messagebox.askyesno('Удалить пресет?', f'Удалить «{name}» и его сохранённую историю?'):
            return
        removed = self.presets.pop(name)
        if not self.write_presets():
            self.presets[name] = removed
            return
        self.current_preset = ''
        self.preset_choice.set('')
        self.preset_list['values'] = sorted(self.presets)
        self.history = []
        self.render_history()
        self.status.set('Пресет удалён.')

    def clear_name(self):
        if self.active_view != 'Диалоги':
            return
        self.name_rect = None
        self.status.set('Область имени отключена. Сохраните пресет, чтобы запомнить изменение.')
        if self.active:
            self.start()

    def render_history(self):
        self.history_view.configure(state='normal')
        self.history_view.delete('1.0', 'end')
        for item in self.history:
            speaker = item.get('speaker', '')
            translated_speaker = item.get('translated_speaker', '')
            title = translated_speaker or speaker or 'Реплика'
            if speaker and translated_speaker and speaker != translated_speaker:
                title += f' ({speaker})'
            self.history_view.insert('end', f"{title}\n{item.get('translation', '')}\n\n")
        self.history_view.configure(state='disabled')
        self.history_view.see('end')

    def add_dialogue(self, speaker, translated_speaker, original, translation):
        if not original:
            return
        if self.history and same_dialogue((self.history[-1].get('speaker', ''), self.history[-1].get('original', '')), (speaker, original)):
            return
        self.history.append({'speaker': speaker, 'translated_speaker': translated_speaker, 'original': original, 'translation': translation})
        self.render_history()
        if self.current_preset in self.presets:
            self.presets[self.current_preset]['history'] = list(self.history)
            self.write_presets()

    def clear_history(self):
        if not self.history or not messagebox.askyesno('Очистить историю?', 'Удалить всю историю текущего диалога?'):
            return
        self.history = []
        self.render_history()
        if self.current_preset in self.presets:
            self.presets[self.current_preset]['history'] = []
            self.write_presets()

    def hotkey_loop(self):
        user32 = ctypes.windll.user32
        registered = []
        for ident, key in ((1, 0x77), (2, 0x78), (3, 0x79), (4, 0x7A)):
            if user32.RegisterHotKey(None, ident, 0x4000, key):
                registered.append(ident)
            else:
                self.hotkeys.put(('hotkey_error', key))
        msg = ctypes.wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:
                self.hotkeys.put(('hotkey', msg.wParam))

    def select(self, target='text'):
        if self.selector:
            return
        if target == 'name' and self.active_view != 'Диалоги':
            messagebox.showinfo('Область имени', 'Область имени доступна в режиме «Диалоги».')
            return
        self.select_target = target
        self.previous_window = ctypes.windll.user32.GetForegroundWindow()
        if target == 'temporary':
            if self.commands:
                self.commands.put(('suspend',))
        else:
            self.stop()
        self.root.withdraw()
        self.root.after(200, self.show_selection)

    def show_selection(self):
        overlay = self.selector = tk.Toplevel(self.root)
        overlay.attributes('-fullscreen', True)
        overlay.attributes('-topmost', True)
        overlay.attributes('-alpha', 0.3)
        overlay.configure(bg='black', cursor='crosshair')
        canvas = tk.Canvas(overlay, bg='black', highlightthickness=0, cursor='crosshair')
        canvas.pack(fill='both', expand=True)
        label = {'name': 'имени персонажа', 'text': 'текста реплики', 'temporary': 'разового перевода'}[self.select_target]
        canvas.create_text(20, 20, anchor='nw', text=f'Выделите область {label}. Esc — отмена', fill='white', font=('Segoe UI', 18))
        state = {}
        def down(e):
            state['start'] = (e.x_root, e.y_root)
            state['box'] = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline='cyan', width=3)
        def drag(e):
            if 'box' in state:
                x, y = state['start']
                canvas.coords(state['box'], x, y, e.x_root, e.y_root)
        def finish(e):
            if 'start' not in state:
                return
            x, y = state['start']
            left, top = min(x, e.x_root), min(y, e.y_root)
            width, height = abs(e.x_root-x), abs(e.y_root-y)
            self.end_selection()
            if width >= 10 and height >= 10:
                selected = {'left': left, 'top': top, 'width': width, 'height': height}
                if self.select_target == 'name':
                    self.name_rect = selected
                    self.status.set('Область имени выбрана. Сохраните пресет или выделите текст.')
                elif self.select_target == 'text':
                    self.last_rect = selected
                    self.start()
                else:
                    self.root.after(300, lambda: self.start_temporary(selected))
            else:
                if self.select_target == 'temporary' and self.commands:
                    self.commands.put(('resume',))
                self.status.set('Область слишком мала. Выделите её заново.')
        canvas.bind('<ButtonPress-1>', down)
        canvas.bind('<B1-Motion>', drag)
        canvas.bind('<ButtonRelease-1>', finish)
        overlay.bind('<Escape>', lambda e: self.cancel_selection())
        overlay.focus_force()

    def end_selection(self):
        if self.selector:
            self.selector.destroy()
            self.selector = None
        self.root.deiconify()
        if self.previous_window:
            ctypes.windll.user32.SetForegroundWindow(self.previous_window)

    def cancel_selection(self):
        self.end_selection()
        if self.select_target == 'temporary' and self.commands:
            self.commands.put(('resume',))

    def ensure_worker(self):
        device = 'cuda' if self.device.get() == 'GPU (NVIDIA)' else 'cpu'
        ocr_device = 'cuda' if self.ocr_device.get() == 'GPU (NVIDIA)' else 'cpu'
        if self.process and (self.loaded_device != device or self.loaded_ocr_device != ocr_device):
            self.unload()
        if not self.process:
            self.messages = mp.Queue()
            self.commands = mp.Queue()
            self.process = mp.Process(target=worker, args=(device, ocr_device, self.messages, self.commands), daemon=True)
            self.process.start()
            self.loaded_device, self.loaded_ocr_device = device, ocr_device
            self.status.set('Загрузка моделей…')

    def start_temporary(self, rect):
        self.ensure_worker()
        self.temporary_pending = True
        self.commands.put(('temporary', rect, self.generation))
        self.status.set('Разовый перевод…')

    def highlight_areas(self):
        areas = [(self.last_rect, '#00e5ff'), (self.name_rect, '#ffb300')]
        areas = [(rect, color) for rect, color in areas if rect]
        if not areas:
            self.status.set('Сначала настройте области текста и имени.')
            return
        if self.commands:
            self.commands.put(('suspend',))
        borders = []
        for rect, color in areas:
            x, y, w, h = (rect[k] for k in ('left', 'top', 'width', 'height'))
            for bx, by, bw, bh in ((x, y, w, 4), (x, y+h-4, w, 4), (x, y, 4, h), (x+w-4, y, 4, h)):
                win = tk.Toplevel(self.root)
                win.withdraw()
                win.overrideredirect(True)
                win.configure(bg=color)
                win.geometry(f'{bw}x{bh}+{bx}+{by}')
                win.attributes('-topmost', True)
                win.update_idletasks()
                hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
                style = ctypes.windll.user32.GetWindowLongW(hwnd, -20)
                ctypes.windll.user32.SetWindowLongW(hwnd, -20, style | 0x08000000 | 0x00000020 | 0x00000080)
                ctypes.windll.user32.ShowWindow(hwnd, 4)
                borders.append(win)
        def finish():
            for win in borders:
                win.destroy()
            if self.commands and not self.selector:
                self.commands.put(('resume',))
        self.root.after(2500, finish)
        self.status.set('Области показаны: голубой — текст, оранжевый — имя.')

    def start(self):
        if not self.last_rect:
            self.select()
            return
        try:
            interval = float(self.interval.get().replace(',', '.'))
            if not 1 <= interval <= 60:
                raise ValueError()
        except ValueError:
            self.status.set('Укажите интервал от 1 до 60 секунд.')
            return
        self.ensure_worker()
        self.active = True
        self.generation += 1
        mode = 'auto' if self.capture_mode.get() == 'Автоматически' else 'manual'
        self.commands.put(('start', self.last_rect, self.name_rect, mode, interval, self.generation, self.active_view == 'Диалоги'))

    def stop(self):
        self.active = False
        self.temporary_pending = False
        self.generation += 1
        if self.unload_mode.get() == 'Автоматически':
            self.unload()
        elif self.process:
            self.commands.put(('pause',))
            self.status.set('Перевод остановлен; модели остаются в памяти.')
        else:
            self.status.set('Перевод остановлен; модели не загружены.')

    def unload(self):
        self.active = False
        self.temporary_pending = False
        self.generation += 1
        if self.process:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            self.process = None
        self.loaded_device = None
        self.loaded_ocr_device = None
        if self.messages:
            self.messages.close()
            self.messages = None
        if self.commands:
            self.commands.close()
            self.commands = None
        self.status.set('Перевод остановлен; модели выгружены.')

    def capture_once(self):
        if self.active and self.commands:
            self.commands.put(('capture',))
            self.status.set('Снимок запрошен…')
        else:
            self.status.set('Сначала включите перевод и выберите область.')

    def apply_settings(self):
        if self.active:
            self.start()

    def toggle(self):
        if self.active:
            self.stop()
        else:
            self.start()

    def poll(self):
        try:
            while True:
                kind, value = self.hotkeys.get_nowait()
                if kind == 'hotkey':
                    if value == 1: self.select('temporary')
                    elif value == 2: self.toggle()
                    elif value == 3: self.capture_once()
                    elif value == 4: self.highlight_areas()
                else:
                    self.status.set(f'Не удалось зарегистрировать F{value - 0x70 + 1}; используйте кнопки.')
        except queue.Empty:
            pass
        if self.messages:
            try:
                while True:
                    kind, generation, value = self.messages.get_nowait()
                    if kind != 'error' and ((not self.active and not self.temporary_pending) or generation != self.generation):
                        continue
                    if kind == 'status': self.status.set(value)
                    elif kind == 'translation':
                        for widget, text in ((self.original, value[0]), (self.translated, value[1])):
                            widget.delete('1.0', 'end')
                            widget.insert('1.0', text)
                    elif kind == 'dialogue':
                        self.add_dialogue(*value)
                    elif kind == 'temporary_done':
                        self.temporary_pending = False
                        self.status.set('Разовый перевод готов.' if value else 'В разовой области текст не найден.')
                        if not self.active and self.unload_mode.get() == 'Автоматически':
                            self.unload()
                    elif kind == 'error':
                        self.unload()
                        self.status.set('Ошибка запуска или обработки. Подробности в сообщении.')
                        messagebox.showerror('Ошибка переводчика', value)
                        break
            except queue.Empty:
                pass
        if self.process and not self.process.is_alive():
            self.unload()
            self.status.set('Процесс перевода завершился. Проверьте зависимости и попробуйте снова.')
        self.root.after(100, self.poll)

    def close(self):
        self.unload()
        self.root.destroy()


if __name__ == '__main__':
    import ctypes.wintypes
    mp.freeze_support()
    root = tk.Tk()
    App(root)
    root.mainloop()
