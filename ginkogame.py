"""은행나무 O/X 대결: 사용자 vs YOLO

아래 [여기만 채우세요] 부분에 데이터셋 경로를 넣고 실행하세요.
best.pt가 없으면 먼저 학습하고, 있으면 바로 게임이 열립니다.

설치: pip install ultralytics pillow
실행: python ginkgo_game.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import random
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from PIL import Image, ImageOps, ImageTk

BASE = Path(__file__).resolve().parent

# ==================== [여기만 채우세요] ====================
# YOLO 데이터셋 경로
#   탐지(상자 라벨) 데이터셋 : data.yaml 파일 경로
#       예) r"C:\ginkgo\dataset\data.yaml"
#   분류(폴더별 사진) 데이터셋 : train, val 폴더가 들어 있는 폴더 경로
#       예) r"C:\ginkgo\dataset"
DATASET_PATH = r"C:\Users\ygh39\OneDrive\문서\TEAM-09-Final-Project\Ginkgo Tree Detection.v1-ginkgo_yolo_v1.yolov11 2\Ginkgo Tree Detection.v1-ginkgo_yolo_v1.yolov11\data.yaml"

# 데이터셋에서 은행나무의 클래스 이름 (분류형이면 폴더 이름)
GINKGO_CLASS = "ginkgo"
# ===========================================================

MODEL_PATH = BASE / "best.pt"
IMAGE_DIR = BASE / "streetview_dataset"   # 게임에 낼 사진 폴더
LABEL_PATH = BASE / "labels.json"

EPOCHS = 100           # 학습 반복 횟수
ROUNDS = 10            # 한 게임의 문제 수
MAX_W, MAX_H = 1000, 650
CONF = 0.10            # YOLO 최소 신뢰도
MATCH_IOU = 0.40       # 문제의 나무와 YOLO 탐지 박스가 같다고 볼 기준


def load_image(name):
    with Image.open(IMAGE_DIR / name) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


class YoloPlayer:
    """문제로 나온 나무 하나를 YOLO가 판정한다. 탐지/분류 모델 모두 지원."""

    def __init__(self, path):
        from ultralytics import YOLO

        if not path.exists():
            raise FileNotFoundError(f"모델 파일이 없습니다: {path}")
        self.model = YOLO(str(path))
        names = list(self.model.names.values())
        if not any(self.is_ginkgo(n) for n in names):
            raise ValueError(
                "이 모델에는 은행나무 클래스가 없습니다.\n"
                f"모델의 클래스: {', '.join(names[:8])} ... (총 {len(names)}개)\n\n"
                "GINKGO_CLASS가 데이터셋의 클래스 이름과 같은지 확인하세요.\n"
                "다시 학습하려면 best.pt를 삭제하고 실행하세요.")
        self.cache = {}

    @staticmethod
    def is_ginkgo(name):
        return name.strip().lower() == GINKGO_CLASS.strip().lower()

    def predict(self, image_name, image, box):
        """반환: (은행나무 여부 또는 None, 신뢰도)"""
        crop = image.crop(tuple(box))

        if self.model.task == "classify":
            r = self.model.predict(crop, verbose=False)[0]
            cls = int(r.probs.top1)
            return self.is_ginkgo(r.names[cls]), float(r.probs.top1conf)

        # 1) 사진 전체에서 탐지한 뒤, 문제의 박스와 가장 많이 겹치는 결과 사용
        if image_name not in self.cache:
            self.cache[image_name] = self.model.predict(
                image, conf=CONF, verbose=False)[0]
        r = self.cache[image_name]
        matches = []
        for b in r.boxes:
            overlap = iou(box, b.xyxy[0].tolist())
            if overlap >= MATCH_IOU:
                matches.append((float(b.conf), overlap, int(b.cls)))
        if matches:
            conf, _, cls = max(matches)
            return self.is_ginkgo(r.names[cls]), conf

        # 2) 못 찾았으면 나무 부분만 잘라서 다시 탐지
        r = self.model.predict(crop, conf=CONF, verbose=False)[0]
        if len(r.boxes):
            best = max(r.boxes, key=lambda b: float(b.conf))
            return self.is_ginkgo(r.names[int(best.cls)]), float(best.conf)
        return None, 0.0


class App:
    def __init__(self, root):
        self.root = root
        root.title("은행나무 O/X 대결 : 나 vs YOLO")

        self.images = sorted(
            p.name for p in IMAGE_DIR.glob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})
        self.labels = self.load_labels()
        self.player = None
        self.mode = "menu"

        self.title = tk.Label(root, font=("맑은 고딕", 15, "bold"), pady=8)
        self.title.pack()
        self.canvas = tk.Canvas(root, width=MAX_W, height=MAX_H,
                                bg="#222", highlightthickness=0)
        self.canvas.pack(padx=10)
        self.info = tk.Label(root, font=("맑은 고딕", 12), height=3)
        self.info.pack()
        self.bar = tk.Frame(root, pady=8)
        self.bar.pack()

        self.canvas.bind("<ButtonPress-1>", self.drag_start)
        self.canvas.bind("<B1-Motion>", self.drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.drag_end)
        root.bind("<Key>", self.on_key)

        self.show_menu()

    # ---------- 공통 ----------
    def load_labels(self):
        if LABEL_PATH.exists():
            return json.loads(LABEL_PATH.read_text(encoding="utf-8"))
        return {}

    def save_labels(self):
        LABEL_PATH.write_text(
            json.dumps(self.labels, ensure_ascii=False, indent=2),
            encoding="utf-8")

    def buttons(self, items):
        for w in self.bar.winfo_children():
            w.destroy()
        for text, command in items:
            tk.Button(self.bar, text=text, command=command, width=14,
                      font=("맑은 고딕", 12, "bold")).pack(side="left", padx=5)

    def draw_image(self, image):
        self.canvas.delete("all")
        self.scale = min(MAX_W / image.width, MAX_H / image.height, 1.0)
        size = (round(image.width * self.scale), round(image.height * self.scale))
        self.ox = (MAX_W - size[0]) // 2
        self.oy = (MAX_H - size[1]) // 2
        self.photo = ImageTk.PhotoImage(image.resize(size))
        self.canvas.create_image(self.ox, self.oy, anchor="nw", image=self.photo)

    def draw_box(self, box, color, text=""):
        x1, y1, x2, y2 = [v * self.scale for v in box]
        x1, x2 = x1 + self.ox, x2 + self.ox
        y1, y2 = y1 + self.oy, y2 + self.oy
        self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=4)
        if text:
            t = self.canvas.create_text(x1 + 5, y1 + 5, anchor="nw", text=text,
                                        fill="white", font=("맑은 고딕", 11, "bold"))
            bg = self.canvas.create_rectangle(self.canvas.bbox(t), fill=color,
                                              outline=color)
            self.canvas.tag_lower(bg, t)

    def show_menu(self):
        self.mode = "menu"
        self.canvas.delete("all")
        trees = sum(len(v) for k, v in self.labels.items() if k in self.images)
        self.title.config(text="은행나무 O/X 대결 : 나 vs YOLO")
        self.canvas.create_text(
            MAX_W // 2, MAX_H // 2, fill="white", font=("맑은 고딕", 18),
            justify="center",
            text=f"사진 {len(self.images)}장 / 정답이 등록된 나무 {trees}그루\n\n"
                 "처음이라면 '정답 만들기'부터 하세요.")
        self.info.config(text="")
        self.buttons([("게임 시작", self.start_game),
                      ("정답 만들기", self.start_labeling)])

    def on_key(self, e):
        key = e.keysym.lower()
        # 한글 입력 상태에서도 쓸 수 있도록 숫자 1(O), 2(X)도 지원
        answer = True if key in ("o", "1") else False if key in ("x", "2") else None
        if self.mode == "label":
            if answer is not None:
                self.assign(answer)
            elif key == "backspace":
                self.undo()
            elif key == "left":
                self.move(-1)
            elif key == "right":
                self.move(1)
        elif self.mode == "question" and answer is not None:
            self.answer(answer)
        elif self.mode == "result" and key in ("return", "space"):
            self.next_question()

    # ---------- 정답 만들기 ----------
    def start_labeling(self):
        if not self.images:
            messagebox.showwarning("사진 없음", f"{IMAGE_DIR} 폴더에 사진을 넣어주세요.")
            return
        # 아직 작업하지 않은 사진부터 시작
        self.index = next((i for i, n in enumerate(self.images)
                           if not self.labels.get(n)), 0)
        self.mode = "label"
        self.buttons([("O 은행나무", lambda: self.assign(True)),
                      ("X 다른 나무", lambda: self.assign(False)),
                      ("마지막 삭제", self.undo),
                      ("◀ 이전", lambda: self.move(-1)),
                      ("다음 ▶", lambda: self.move(1)),
                      ("메뉴", self.show_menu)])
        self.show_label_image()

    def show_label_image(self):
        name = self.images[self.index]
        self.image = load_image(name)
        self.pending = None
        self.redraw_labels()

    def redraw_labels(self):
        name = self.images[self.index]
        self.draw_image(self.image)
        for t in self.labels.get(name, []):
            self.draw_box(t["box"], "#2e9e44" if t["ginkgo"] else "#d33",
                          "O 은행" if t["ginkgo"] else "X 다른 나무")
        if self.pending:
            self.draw_box(self.pending, "#ffcc00")
        self.title.config(text=f"정답 만들기 {self.index + 1}/{len(self.images)} : {name}")
        self.info.config(text="나무를 마우스로 드래그해 감싼 뒤 O(1) 또는 X(2)를 누르세요.\n"
                              "정답은 자동 저장됩니다.")

    def to_image(self, x, y):
        ix = min(max((x - self.ox) / self.scale, 0), self.image.width)
        iy = min(max((y - self.oy) / self.scale, 0), self.image.height)
        return ix, iy

    def drag_start(self, e):
        if self.mode == "label":
            self.start = self.to_image(e.x, e.y)

    def drag_move(self, e):
        if self.mode == "label":
            x1, y1 = self.start
            x2, y2 = self.to_image(e.x, e.y)
            self.pending = [round(min(x1, x2)), round(min(y1, y2)),
                            round(max(x1, x2)), round(max(y1, y2))]
            self.redraw_labels()

    def drag_end(self, e):
        if self.mode == "label" and self.pending:
            x1, y1, x2, y2 = self.pending
            if x2 - x1 < 10 or y2 - y1 < 10:   # 실수로 한 클릭은 무시
                self.pending = None
                self.redraw_labels()

    def assign(self, is_ginkgo):
        if not self.pending:
            return
        self.labels.setdefault(self.images[self.index], []).append(
            {"box": self.pending, "ginkgo": is_ginkgo})
        self.pending = None
        self.save_labels()
        self.redraw_labels()

    def undo(self):
        trees = self.labels.get(self.images[self.index])
        if self.pending:
            self.pending = None
        elif trees:
            trees.pop()
            self.save_labels()
        self.redraw_labels()

    def move(self, step):
        self.index = (self.index + step) % len(self.images)
        self.show_label_image()

    # ---------- 게임 ----------
    def start_game(self):
        usable = [n for n in self.images if self.labels.get(n)]
        if not usable:
            messagebox.showwarning("정답 없음", "'정답 만들기'를 먼저 해주세요.")
            return
        if self.player is None:
            self.info.config(text="YOLO 모델을 불러오는 중입니다...")
            self.root.update()
            try:
                self.player = YoloPlayer(MODEL_PATH)
            except Exception as err:
                messagebox.showerror("모델 오류", str(err))
                self.info.config(text="")
                return
        # 사진을 겹치지 않게 뽑고, 각 사진에서 나무 한 그루를 무작위 선택
        picked = random.sample(usable, min(ROUNDS, len(usable)))
        self.questions = [(n, random.choice(self.labels[n])) for n in picked]
        self.number = 0
        self.my_score = 0
        self.yolo_score = 0
        self.next_question()

    def next_question(self):
        if self.number >= len(self.questions):
            self.finish()
            return
        self.mode = "busy"
        name, self.tree = self.questions[self.number]
        self.number += 1
        self.image = load_image(name)
        self.draw_image(self.image)
        self.draw_box(self.tree["box"], "#ffcc00", "이 나무는?")
        self.title.config(text=f"문제 {self.number}/{len(self.questions)}    "
                               f"나 {self.my_score} : {self.yolo_score} YOLO")
        self.info.config(text="YOLO가 생각 중...")
        self.buttons([])
        self.root.update()

        # YOLO의 답은 미리 정해 두고, 사용자가 답한 뒤에 동시에 공개
        try:
            self.guess = self.player.predict(name, self.image, self.tree["box"])
        except Exception as err:
            messagebox.showerror("YOLO 오류", str(err))
            self.show_menu()
            return
        self.root.update()          # 생각 중에 누른 입력은 여기서 무시됨
        self.mode = "question"
        self.info.config(text="노란 상자 안의 나무는 은행나무일까요?  (O/1 또는 X/2)")
        self.buttons([("O 은행나무", lambda: self.answer(True)),
                      ("X 아니다", lambda: self.answer(False)),
                      ("메뉴", self.show_menu)])

    def answer(self, mine):
        if self.mode != "question":
            return
        self.mode = "result"
        truth = self.tree["ginkgo"]
        yolo, conf = self.guess
        me_ok = mine == truth
        yolo_ok = yolo == truth      # 판정 실패(None)는 오답
        self.my_score += me_ok
        self.yolo_score += yolo_ok

        ox = {True: "O", False: "X", None: "판정 못함"}
        mark = {True: "정답!", False: "오답"}
        yolo_text = ox[yolo] + (f" ({conf:.0%})" if yolo is not None else "")
        color = "#2e9e44" if truth else "#d33"
        self.draw_box(self.tree["box"], color,
                      "정답: 은행나무" if truth else "정답: 다른 나무")
        self.title.config(text=f"문제 {self.number}/{len(self.questions)}    "
                               f"나 {self.my_score} : {self.yolo_score} YOLO")
        self.info.config(text=f"나: {ox[mine]} → {mark[me_ok]}\n"
                              f"YOLO: {yolo_text} → {mark[yolo_ok]}")
        last = self.number >= len(self.questions)
        self.buttons([("결과 보기" if last else "다음 문제", self.next_question),
                      ("메뉴", self.show_menu)])

    def finish(self):
        self.mode = "end"
        if self.my_score > self.yolo_score:
            result = "당신의 승리!"
        elif self.my_score < self.yolo_score:
            result = "YOLO의 승리!"
        else:
            result = "무승부!"
        self.canvas.delete("all")
        self.canvas.create_text(
            MAX_W // 2, MAX_H // 2, fill="white", justify="center",
            font=("맑은 고딕", 28, "bold"),
            text=f"{result}\n\n나 {self.my_score} : {self.yolo_score} YOLO\n"
                 f"(총 {len(self.questions)}문제)")
        self.title.config(text="게임 종료")
        self.info.config(text="")
        self.buttons([("다시 하기", self.start_game), ("메뉴", self.show_menu)])


def train_model():
    """DATASET_PATH의 데이터셋으로 학습해 best.pt를 만든다."""
    from ultralytics import YOLO

    data = Path(DATASET_PATH)
    if not data.is_absolute():
        data = BASE / data
    if not data.exists():
        raise SystemExit(f"데이터셋을 찾을 수 없습니다: {data}")

    # 폴더면 분류 모델, yaml 파일이면 탐지 모델
    classify = data.is_dir()
    model = YOLO("yolo11n-cls.pt" if classify else "yolo11n.pt")
    model.train(data=str(data), epochs=EPOCHS,
                imgsz=224 if classify else 640, patience=20,workers = 0)
    shutil.copy(model.trainer.best, MODEL_PATH)
    print(f"학습 완료: {MODEL_PATH}")


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        if DATASET_PATH:
            train_model()
        else:
            print("best.pt가 없고 DATASET_PATH도 비어 있습니다. "
                  "'정답 만들기'만 사용할 수 있습니다.")
    IMAGE_DIR.mkdir(exist_ok=True)
    root = tk.Tk()
    App(root)
    root.mainloop()