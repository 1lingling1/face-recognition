# -*- coding: utf-8 -*-
import cv2
import numpy as np
import json
import os
import sys
import math
import time
import tkinter as tk
from tkinter import messagebox, filedialog, simpledialog
from PIL import Image, ImageDraw, ImageFont, ImageTk
import mysql.connector
from mysql.connector import Error
from datetime import datetime
import face_recognition
import mediapipe as mp

# ==========================================
# 1. 全局配置
# ==========================================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'database': 'face_attendance'
}
TOLERANCE = 0.5
SNAPSHOT_DIR = 'snapshots'
if not os.path.exists(SNAPSHOT_DIR): os.makedirs(SNAPSHOT_DIR)


def get_chinese_font():
    paths = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simsun.ttc", "/System/Library/Fonts/PingFang.ttc"]
    for p in paths:
        if os.path.exists(p): return ImageFont.truetype(p, 20)
    return ImageFont.load_default()


GLOBAL_FONT = get_chinese_font()


# ==========================================
# 2. 增强型工具函数 (支持中文路径/内存连续)
# ==========================================
def safe_imwrite(path, img):
    try:
        is_success, buffer = cv2.imencode(".jpg", img)
        if is_success:
            with open(path, "wb") as f: f.write(buffer)
            return True
        return False
    except Exception as e:
        print(f"写入失败: {e}"); return False


def safe_imread(path):
    try:
        with open(path, "rb") as f:
            chunk = np.frombuffer(f.read(), dtype=np.uint8)
            return cv2.imdecode(chunk, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"读取失败: {e}"); return None


def clean_img(frame):
    if frame is None: return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8).copy()


# ==========================================
# 3. 数据库管理 (增强版)
# ==========================================
class DatabaseManager:
    def __init__(self):
        self.conn = None
        self.connect()
        self.create_tables()

    def connect(self):
        try:
            self.conn = mysql.connector.connect(**DB_CONFIG)
            return True
        except Error as e:
            print(f"DB Error: {e}"); return False

    def create_tables(self):
        if self.conn is None: return
        try:
            cursor = self.conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(100) NOT NULL,
                    encoding_data JSON NOT NULL,
                    photo_path VARCHAR(500),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_name VARCHAR(100) NOT NULL,
                    check_in_time DATETIME NOT NULL,
                    image_path VARCHAR(500),
                    sign_type VARCHAR(10) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self.conn.commit()
            cursor.close()
        except Error as e:
            print(f"Create Table Error: {e}")

    def save_user(self, name, encoding, photo_path):
        if self.conn is None: return False
        try:
            cursor = self.conn.cursor()
            encoding_json = json.dumps(encoding.tolist())
            sql = "INSERT INTO users (name, encoding_data, photo_path) VALUES (%s, %s, %s)"
            cursor.execute(sql, (name, encoding_json, photo_path))
            self.conn.commit();
            cursor.close();
            return True
        except Error as e:
            print(f"Save Error: {e}"); return False

    def load_known_faces(self):
        known_encodings, known_names = [], []
        if self.conn is None: return known_encodings, known_names
        try:
            cursor = self.conn.cursor(dictionary=True)
            cursor.execute("SELECT name, encoding_data FROM users")
            for row in cursor.fetchall():
                known_names.append(row['name'])
                known_encodings.append(np.array(json.loads(row['encoding_data'])))
            cursor.close()
        except Error as e:
            print(f"Load Error: {e}")
        return known_encodings, known_names

    def log_attendance(self, name, image_path, sign_type):
        if self.conn is None: return False
        try:
            cursor = self.conn.cursor()
            # 增加 sign_type (IN/OUT)
            sql = "INSERT INTO attendance_logs (user_name, check_in_time, image_path, sign_type) VALUES (%s, %s, %s, %s)"
            cursor.execute(sql, (name, datetime.now(), image_path, sign_type))
            self.conn.commit();
            cursor.close();
            return True
        except Error as e:
            print(f"Log Error: {e}"); return False


# ==========================================
# 4. 活体检测引擎 (MediaPipe 版)
# ==========================================
class LivenessEngine:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
        self.face_3d_model = np.array(
            [[0.0, 0.0, 0.0], [0.0, -330.0, -65.0], [-225.0, 170.0, -135.0], [225.0, 170.0, -135.0],
             [-150.0, -150.0, -125.0], [150.0, -150.0, -125.0]], dtype=np.float64)
        self.mp_indices = [1, 152, 33, 263, 61, 291]
        self.state, self.prev_pitch = 0, 0

    def reset(self):
        self.state, self.prev_pitch = 0, 0

    def process(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        if not results.multi_face_landmarks: return False, "未检测到人脸"

        face_landmarks = results.multi_face_landmarks[0]
        h, w, _ = frame.shape
        image_points = np.array(
            [[face_landmarks.landmark[idx].x * w, face_landmarks.landmark[idx].y * h] for idx in self.mp_indices],
            dtype=np.float64)

        cam_matrix = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
        success, rot_vec, _ = cv2.solvePnP(self.face_3d_model, image_points, cam_matrix, np.zeros((4, 1)))

        if success:
            rmat, _ = cv2.Rodrigues(rot_vec)
            sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
            pitch = math.atan2(rmat[2, 1], rmat[2, 2]) if sy > 1e-6 else math.atan2(-rmat[1, 2], rmat[1, 1])
            yaw = math.atan2(-rmat[2, 0], sy) if sy > 1e-6 else math.atan2(-rmat[2, 0], sy)
            pitch, yaw = np.degrees(pitch), np.degrees(yaw)

            if self.state == 0 and (self.prev_pitch - pitch) > 15:
                self.state = 1;
                return False, "点头成功！请左右摇头"
            elif self.state == 1 and abs(yaw) > 20:
                self.state = 2;
                return True, "活体检测通过！"

            self.prev_pitch = pitch
            return (True if self.state == 2 else False), ("请向下点头" if self.state == 0 else "请左右摇头")
        return False, "计算中..."


# ==========================================
# 5. GUI 主程序 (集成批量导入与签到签退)
# ==========================================
class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("企业级人脸考勤系统")
        self.root.geometry("1200x850")

        self.db = DatabaseManager()
        self.liveness = LivenessEngine()
        self.current_mode = "签到"  # 默认模式
        self.last_rec_time = 0
        self.cap = None
        self.known_encodings = []
        self.known_names = []

        self.setup_ui()
        self.refresh_faces()
        self.start_camera()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def setup_ui(self):
        # 顶部栏
        top = tk.Frame(self.root, bg="#2c3e50", pady=10)
        top.pack(fill=tk.X)
        tk.Label(top, text="AI 人脸考勤系统", fg="white", bg="#2c3e50", font=("SimHei", 18, "bold")).pack(side=tk.LEFT,
                                                                                                          padx=20)

        # 模式切换按钮
        self.mode_btn = tk.Button(top, text=f"当前模式: {self.current_mode}", command=self.toggle_mode, bg="#f1c40f",
                                  font=("SimHei", 12, "bold"))
        self.mode_btn.pack(side=tk.LEFT, padx=20)

        tk.Button(top, text="批量导入员工", command=self.batch_import, bg="#9b59b6", fg="white").pack(side=tk.RIGHT,
                                                                                                      padx=10)
        tk.Button(top, text="手动注册", command=self.register_user, bg="#3498db", fg="white").pack(side=tk.RIGHT,
                                                                                                   padx=10)
        tk.Button(top, text="刷新库", command=self.refresh_faces, bg="#2ecc71", fg="white").pack(side=tk.RIGHT, padx=10)

        self.video_label = tk.Label(self.root, bg="black")
        self.video_label.pack(pady=20, expand=True)

        self.status_var = tk.StringVar(value="状态: 等待启动")
        tk.Label(self.root, textvariable=self.status_var, font=("SimHei", 16), fg="#e74c3c").pack(pady=10)

        self.log_text = tk.Text(self.root, height=10, font=("Consolas", 10))
        self.log_text.pack(fill=tk.X, padx=20, pady=10)

    def toggle_mode(self):
        self.current_mode = "签退" if self.current_mode == "签到" else "签到"
        self.mode_btn.config(text=f"当前模式: {self.current_mode}")
        self.append_log(f"切换至 【{self.current_mode}】 模式")

    def append_log(self, msg):
        self.log_text.insert(tk.END, f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")
        self.log_text.see(tk.END)

    def refresh_faces(self):
        self.known_encodings, self.known_names = self.db.load_known_faces()
        self.append_log(f"人脸库刷新，共 {len(self.known_names)} 人")

    def batch_import(self):
        folder = filedialog.askdirectory(title="请选择员工照片文件夹")
        if not folder: return

        files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        success_count = 0

        for filename in files:
            # 假设文件名格式为: 姓名.jpg 或 姓名_工号.jpg
            name = os.path.splitext(filename)[0].split('_')[0]
            path = os.path.join(folder, filename)

            # 安全读取并处理
            img = safe_imread(path)
            if img is None: continue

            img_clean = clean_img(img)
            try:
                encs = face_recognition.face_encodings(img_clean)
                if encs:
                    # 保存到数据库，照片路径记录为原路径
                    if self.db.save_user(name, encs[0], path):
                        success_count += 1
            except Exception as e:
                print(f"导入 {filename} 失败: {e}")

        self.refresh_faces()
        messagebox.showinfo("导入完成", f"成功导入 {success_count}/{len(files)} 个员工")

    def register_user(self):
        name = simpledialog.askstring("注册", "请输入员工姓名:")
        if not name: return
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头")
            return
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            try:
                path = os.path.join(SNAPSHOT_DIR, f"reg_{name}.jpg")
                safe_imwrite(path, frame)
                img_clean = clean_img(frame)
                encodings = face_recognition.face_encodings(img_clean)
                if encodings:
                    if self.db.save_user(name, encodings[0], path):
                        messagebox.showinfo("成功", f"用户 {name} 注册成功！")
                        self.refresh_faces()
                    else:
                        messagebox.showerror("失败", "数据库保存失败")
                else:
                    messagebox.showerror("失败", "未检测到人脸")
            except Exception as e:
                messagebox.showerror("识别崩溃", f"引擎错误: {e}")

    def draw_chinese_text(self, img, text, pos, color=(0, 255, 0)):
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        draw.text(pos, text, font=GLOBAL_FONT, fill=color)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def start_camera(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.append_log("警告: 无法打开摄像头，请检查设备")
            self.status_var.set("状态: 摄像头未就绪")
        else:
            self.update_frame()

    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            self.root.after(500, self.update_frame)
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.root.after(500, self.update_frame)
            return

        is_live, status_msg = self.liveness.process(frame)
        self.status_var.set(f"状态: {status_msg}")

        current_time = time.time()
        if is_live and (current_time - self.last_rec_time > 1.0):
            self.last_rec_time = current_time
            try:
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_clean = clean_img(small_frame)
                face_locs = face_recognition.face_locations(rgb_clean)
                face_encs = face_recognition.face_encodings(rgb_clean, face_locs)

                for enc in face_encs:
                    distances = face_recognition.face_distance(self.known_encodings, enc)
                    if len(distances) > 0 and np.min(distances) < TOLERANCE:
                        name = self.known_names[np.argmin(distances)]

                        # 记录签到还是签退
                        sign_type = "IN" if self.current_mode == "签到" else "OUT"
                        img_path = os.path.join(SNAPSHOT_DIR,
                                                f"{name}_{sign_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                        safe_imwrite(img_path, frame)

                        if self.db.log_attendance(name, img_path, sign_type):
                            self.append_log(f"【{self.current_mode}成功】{name}")
                            self.status_var.set(f"结果: {name} {self.current_mode}成功！")
                            self.liveness.reset()
                            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 255, 0), 20)
            except Exception as e:
                print(f"识别隔离异常: {e}")

        frame = self.draw_chinese_text(frame, self.status_var.get(), (20, 20))
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb).resize((800, 600))
        img_tk = ImageTk.PhotoImage(img_pil)
        self.video_label.config(image=img_tk)
        self.video_label.image = img_tk
        self.root.after(10, self.update_frame)


    def on_close(self):
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AttendanceApp(root)
    root.mainloop()
