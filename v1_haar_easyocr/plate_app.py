"""
Number Plate Recognition App
Install:
    pip install opencv-python customtkinter pillow easyocr
Folder layout:
    plate_app.py
    models/haarcascade_russian_plate_number.xml
"""

import os
import re
import csv
import time
import sqlite3
import threading
from datetime import datetime

import cv2
import customtkinter as ctk
from PIL import Image
from tkinter import ttk, filedialog, messagebox

HAAR_PATH = os.path.join("models", "haarcascade_russian_plate_number.xml")
PLATES_DIR = "plates"
DB_PATH = "plates.db"
MIN_AREA = 500
AUTO_SAVE_COOLDOWN = 30

PLATE_REGEX = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$")

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class PlateDB:
    def __init__(self, path=DB_PATH):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS plates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT NOT NULL,
                confidence REAL,
                image_path TEXT,
                created_at TEXT NOT NULL)"""
        )
        self.conn.commit()

    def add(self, plate, conf, image_path):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.conn.execute(
            "INSERT INTO plates (plate_number, confidence, image_path, created_at) VALUES (?,?,?,?)",
            (plate, conf, image_path, ts),
        )
        self.conn.commit()

    def all(self):
        return self.conn.execute(
            "SELECT id, plate_number, confidence, created_at, image_path FROM plates ORDER BY id DESC"
        ).fetchall()

    def delete(self, row_id):
        self.conn.execute("DELETE FROM plates WHERE id=?", (row_id,))
        self.conn.commit()


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Number Plate Recognition")
        self.geometry("1280x760")
        self.minsize(1100, 700)

        os.makedirs(PLATES_DIR, exist_ok=True)
        self.db = PlateDB()

        if not os.path.exists(HAAR_PATH):
            messagebox.showerror("Error", f"Haar cascade not found:\n{os.path.abspath(HAAR_PATH)}")
            self.destroy()
            raise SystemExit
        self.cascade = cv2.CascadeClassifier(HAAR_PATH)

        self.cap = None
        self.running = False
        self.frame = None
        self.roi = None
        self.reader = None
        self.ocr_busy = False
        self.ocr_result = None
        self.last_auto_ocr = 0
        self.recent = {}

        self._build_ui()
        self._load_history()
        threading.Thread(target=self._load_ocr, daemon=True).start()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30, self._loop)

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, corner_radius=0, height=60)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(header, text="Number Plate Recognition",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(side="left", padx=20, pady=12)
        self.status = ctk.CTkLabel(header, text="Loading OCR engine...", text_color="#f0ad4e")
        self.status.pack(side="right", padx=20)

        left = ctk.CTkFrame(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(15, 7), pady=15)
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)

        self.video = ctk.CTkLabel(left, text="Camera is off\nPress 'Start Camera'",
                                  font=ctk.CTkFont(size=16), fg_color="#111", corner_radius=10)
        self.video.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        btns = ctk.CTkFrame(left, fg_color="transparent")
        btns.grid(row=1, column=0, pady=(0, 12))
        self.btn_cam = ctk.CTkButton(btns, text="Start Camera", width=150, command=self.toggle_camera)
        self.btn_cam.grid(row=0, column=0, padx=6)
        ctk.CTkButton(btns, text="Capture & Read", width=150, fg_color="#2e8b57",
                      hover_color="#237044", command=self.capture_and_read).grid(row=0, column=1, padx=6)
        ctk.CTkButton(btns, text="Open Image", width=150, fg_color="#6c5ce7",
                      hover_color="#5848c2", command=self.open_image).grid(row=0, column=2, padx=6)
        self.auto_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(btns, text="Auto read & save", variable=self.auto_var).grid(row=0, column=3, padx=14)

        right = ctk.CTkFrame(self)
        right.grid(row=1, column=1, sticky="nsew", padx=(7, 15), pady=15)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(right, text="Detected Plate", font=ctk.CTkFont(size=15, weight="bold")
                     ).grid(row=0, column=0, sticky="w", padx=15, pady=(12, 4))

        self.plate_img = ctk.CTkLabel(right, text="No plate yet", fg_color="#111",
                                      corner_radius=8, height=110)
        self.plate_img.grid(row=1, column=0, sticky="ew", padx=15)

        res = ctk.CTkFrame(right, fg_color="transparent")
        res.grid(row=2, column=0, sticky="ew", padx=15, pady=10)
        res.grid_columnconfigure(0, weight=1)
        self.plate_entry = ctk.CTkEntry(res, placeholder_text="Plate number",
                                        font=ctk.CTkFont(size=24, weight="bold", family="Consolas"),
                                        height=50, justify="center")
        self.plate_entry.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.info = ctk.CTkLabel(res, text="", text_color="gray")
        self.info.grid(row=1, column=0, sticky="w", pady=4)
        ctk.CTkButton(res, text="Save", width=110, command=self.save_current
                      ).grid(row=1, column=1, sticky="e", pady=4)

        hist = ctk.CTkFrame(right)
        hist.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 10))
        hist.grid_columnconfigure(0, weight=1)
        hist.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(hist, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=5, pady=5)
        ctk.CTkLabel(top, text="Saved Plates", font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")
        ctk.CTkButton(top, text="Export CSV", width=90, height=26, command=self.export_csv).pack(side="right")
        ctk.CTkButton(top, text="Delete", width=70, height=26, fg_color="#c0392b",
                      hover_color="#992d22", command=self.delete_selected).pack(side="right", padx=6)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#2b2b2b", foreground="white", fieldbackground="#2b2b2b",
                        rowheight=26, borderwidth=0)
        style.configure("Treeview.Heading", background="#1f538d", foreground="white", relief="flat")
        style.map("Treeview", background=[("selected", "#1f538d")])

        cols = ("id", "plate", "conf", "time")
        self.tree = ttk.Treeview(hist, columns=cols, show="headings")
        for c, t, w in (("id", "ID", 40), ("plate", "Plate", 130), ("conf", "Conf", 60), ("time", "Time", 150)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        self.tree.grid(row=1, column=0, sticky="nsew", padx=5, pady=(0, 5))
        sb = ttk.Scrollbar(hist, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.grid(row=1, column=1, sticky="ns")
        self.tree.bind("<Double-1>", self.preview_selected)

    def _load_ocr(self):
        try:
            import easyocr
            self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            self.status.configure(text="OCR ready", text_color="#2ecc71")
        except Exception as e:
            self.status.configure(text="OCR failed (pip install easyocr)", text_color="#e74c3c")
            print("OCR error:", e)

    @staticmethod
    def _preprocess(roi):
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        return gray

    def _ocr_worker(self, roi):
        try:
            img = self._preprocess(roi)
            results = self.reader.readtext(
                img, detail=1, paragraph=False,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            results.sort(key=lambda r: r[0][0][0])
            text = "".join(r[1] for r in results)
            text = re.sub(r"[^A-Z0-9]", "", text.upper())
            conf = sum(r[2] for r in results) / len(results) if results else 0.0
            self.ocr_result = (text, conf, roi.copy())
        except Exception as e:
            print("OCR error:", e)
            self.ocr_result = ("", 0.0, roi.copy())
        finally:
            self.ocr_busy = False

    def run_ocr(self, roi):
        if self.reader is None:
            self.info.configure(text="OCR engine still loading...")
            return
        if self.ocr_busy:
            return
        self.ocr_busy = True
        self.info.configure(text="Reading plate...")
        threading.Thread(target=self._ocr_worker, args=(roi,), daemon=True).start()

    def toggle_camera(self):
        if self.running:
            self.running = False
            if self.cap:
                self.cap.release()
            self.btn_cam.configure(text="Start Camera")
            self.video.configure(image=None, text="Camera is off\nPress 'Start Camera'")
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open camera.")
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.running = True
        self.btn_cam.configure(text="Stop Camera")

    def _detect(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h0, w0 = gray.shape
        small = cv2.resize(gray, (w0 // 2, h0 // 2))
        plates = self.cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=4, minSize=(30, 15))

        best, best_area = None, 0
        for (x, y, w, h) in plates:
            x, y, w, h = x * 2, y * 2, w * 2, h * 2
            area = w * h
            if area > MIN_AREA:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img, "Number Plate", (x, max(y - 10, 15)),
                            cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255, 0, 255), 2)
                if area > best_area:
                    best_area, best = area, (x, y, w, h)
        roi = None
        if best:
            x, y, w, h = best
            pad = 5
            roi = img[max(y - pad, 0): y + h + pad, max(x - pad, 0): x + w + pad].copy()
        return img, roi

    def _loop(self):
        if self.running and self.cap:
            ok, img = self.cap.read()
            if ok:
                img, roi = self._detect(img)
                self.frame = img.copy()
                if roi is not None and roi.size:
                    self.roi = roi
                    self._show_plate_crop(roi)
                    if self.auto_var.get() and time.time() - self.last_auto_ocr > 1.5:
                        self.last_auto_ocr = time.time()
                        self.run_ocr(roi)
                self._show_frame(img)

        if self.ocr_result is not None:
            text, conf, roi = self.ocr_result
            self.ocr_result = None
            self._apply_ocr(text, conf, roi)

        self.after(30, self._loop)

    def _show_frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        w = max(self.video.winfo_width() - 10, 320)
        h = max(self.video.winfo_height() - 10, 240)
        scale = min(w / pil.width, h / pil.height)
        size = (int(pil.width * scale), int(pil.height * scale))
        img = ctk.CTkImage(light_image=pil, dark_image=pil, size=size)
        self.video.configure(image=img, text="")
        self.video.image = img

    def _show_plate_crop(self, roi):
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        scale = min(330 / pil.width, 100 / pil.height)
        size = (max(int(pil.width * scale), 1), max(int(pil.height * scale), 1))
        img = ctk.CTkImage(light_image=pil, dark_image=pil, size=size)
        self.plate_img.configure(image=img, text="")
        self.plate_img.image = img

    def _apply_ocr(self, text, conf, roi):
        self.plate_entry.delete(0, "end")
        self.plate_entry.insert(0, text)
        valid = bool(PLATE_REGEX.match(text))
        tag = "valid format" if valid else "check manually"
        self.info.configure(text=f"Confidence {conf*100:.0f}%  |  {tag}",
                            text_color="#2ecc71" if valid else "#f0ad4e")
        self._last_conf = conf
        self._last_roi = roi

        if self.auto_var.get() and valid and conf > 0.5:
            now = time.time()
            if now - self.recent.get(text, 0) > AUTO_SAVE_COOLDOWN:
                self.recent[text] = now
                self.save_current()

    def capture_and_read(self):
        if self.roi is None:
            messagebox.showinfo("No plate", "No number plate detected yet.")
            return
        self.run_ocr(self.roi)

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        if self.running:
            self.toggle_camera()
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "Could not read image.")
            return
        img = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
        img, roi = self._detect(img)
        self._show_frame(img)
        if roi is None:
            messagebox.showinfo("No plate", "No plate found in this image.")
            return
        self.roi = roi
        self._show_plate_crop(roi)
        self.run_ocr(roi)

    def save_current(self):
        plate = re.sub(r"[^A-Z0-9]", "", self.plate_entry.get().upper())
        roi = getattr(self, "_last_roi", None)
        if roi is None:
            roi = self.roi
        if not plate or roi is None:
            messagebox.showinfo("Nothing to save", "Read a plate first.")
            return
        fname = os.path.join(PLATES_DIR, f"{plate}_{datetime.now():%Y%m%d_%H%M%S}.jpg")
        cv2.imwrite(fname, roi)
        self.db.add(plate, getattr(self, "_last_conf", 0.0), fname)
        self._load_history()
        self.info.configure(text=f"Saved {plate}", text_color="#2ecc71")

    def _load_history(self):
        self.tree.delete(*self.tree.get_children())
        for rid, plate, conf, ts, _ in self.db.all():
            self.tree.insert("", "end", values=(rid, plate, f"{(conf or 0)*100:.0f}%", ts))

    def delete_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        if messagebox.askyesno("Delete", "Delete selected record(s)?"):
            for s in sel:
                self.db.delete(self.tree.item(s)["values"][0])
            self._load_history()

    def preview_selected(self, _):
        sel = self.tree.selection()
        if not sel:
            return
        rid = self.tree.item(sel[0])["values"][0]
        for r in self.db.all():
            if r[0] == rid and r[4] and os.path.exists(r[4]):
                self._show_plate_crop(cv2.imread(r[4]))
                self.plate_entry.delete(0, "end")
                self.plate_entry.insert(0, r[1])

    def export_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile="plates_export.csv")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ID", "Plate", "Confidence", "Time", "Image"])
            w.writerows(self.db.all())
        messagebox.showinfo("Exported", f"Saved to {path}")

    def _on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()