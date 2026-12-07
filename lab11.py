import sys
import math
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QGridLayout, QMessageBox,
    QFileDialog
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt


# Тела (вариант 5)
TETRAHEDRON = "tetrahedron"
OCTAHEDRON = "octahedron"
SOLIDS = (TETRAHEDRON, OCTAHEDRON)

# Виды проекций
CENTRAL = "central"
ORTHO = "ortho"
PROJECTIONS = (CENTRAL, ORTHO)

SOLID_NAMES = {TETRAHEDRON: "Тетраэдр", OCTAHEDRON: "Октаэдр"}
PROJECTION_NAMES = {CENTRAL: "центральная проекция", ORTHO: "ортографическая проекция"}
SOLID_COLORS = {TETRAHEDRON: [255, 0, 0], OCTAHEDRON: [0, 0, 255]}

MAX_CANVAS = 3000


def numpy_to_qpixmap(arr):
    arr = np.ascontiguousarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def draw_line(img, x1, y1, x2, y2, color):
    # целочисленный алгоритм Брезенхема
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy
    h, w = img.shape[:2]
    while True:
        if 0 <= x1 < w and 0 <= y1 < h:
            img[y1, x1] = color
        if x1 == x2 and y1 == y2:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy


def draw_segment(img, p1, p2, color, thick=False):
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    draw_line(img, x1, y1, x2, y2, color)
    if thick:
        draw_line(img, x1 + 1, y1, x2 + 1, y2, color)
        draw_line(img, x1, y1 + 1, x2, y2 + 1, color)


# ---------------------------------------------------------------- тела
def tetrahedron(size):
    # вершины правильного тетраэдра, вписанного в куб со стороной 2 * size
    vertices = size * np.array([[1, 1, 1],
                                [1, -1, -1],
                                [-1, 1, -1],
                                [-1, -1, 1]], dtype=np.float64)
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    return vertices, edges


def octahedron(size):
    # вершины октаэдра лежат на координатных осях на расстоянии size от начала
    vertices = size * np.array([[1, 0, 0], [-1, 0, 0],
                                [0, 1, 0], [0, -1, 0],
                                [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    # рёбра соединяют все пары вершин, кроме противоположных (0-1, 2-3, 4-5)
    edges = [(i, j) for i in range(6) for j in range(i + 1, 6) if i // 2 != j // 2]
    return vertices, edges


BUILDERS = {
    TETRAHEDRON: tetrahedron,
    OCTAHEDRON: octahedron,
}


# ---------------------------------------------------------------- матрицы преобразований
# Точки записываются строками [x y z 1], поэтому преобразование имеет вид P' = P * M.
def translation_matrix(tx, ty, tz):
    m = np.eye(4, dtype=np.float64)
    m[3, :3] = (tx, ty, tz)
    return m


def rotation_z_matrix(a):
    # поворот системы координат вокруг оси z
    c = math.cos(a)
    s = math.sin(a)
    return np.array([[c, s, 0.0, 0.0],
                     [-s, c, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def rotation_x_matrix(a):
    # поворот системы координат вокруг оси x
    c = math.cos(a)
    s = math.sin(a)
    return np.array([[1.0, 0.0, 0.0, 0.0],
                     [0.0, c, -s, 0.0],
                     [0.0, s, c, 0.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def mirror_x_matrix():
    # изменение направления оси x (переход к левосторонней системе наблюдателя)
    return np.diag([-1.0, 1.0, 1.0, 1.0])


def eye_position(rho, phi, theta):
    # точка наблюдения E в мировых координатах по сферическим (rho, phi, theta)
    return (rho * math.sin(phi) * math.cos(theta),
            rho * math.sin(phi) * math.sin(theta),
            rho * math.cos(phi))


def view_matrix(rho, phi_deg, theta_deg):
    # V = T * Rz(90° - theta) * Rx(180° - phi) * S:
    # перенос начала координат из O в E, поворот вокруг оси z, поворот вокруг оси x,
    # изменение направления оси x. Начало видовых координат лежит в точке E,
    # ось z направлена от E к O.
    phi = math.radians(phi_deg)
    theta = math.radians(theta_deg)
    ex, ey, ez = eye_position(rho, phi, theta)
    return (translation_matrix(-ex, -ey, -ez)
            @ rotation_z_matrix(math.pi / 2 - theta)
            @ rotation_x_matrix(math.pi - phi)
            @ mirror_x_matrix())


def central_matrix(d):
    # центральная проекция на плоскость z = d
    return np.array([[1.0, 0.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 1.0 / d],
                     [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)


def ortho_matrix():
    # ортографическая проекция вдоль оси z на плоскость z = 0
    return np.diag([1.0, 1.0, 0.0, 1.0])


# ---------------------------------------------------------------- проецирование
def project(vertices, V, kind, d):
    # Возвращает экранные координаты (X, Y) вершин и признак того, что вершина
    # может быть спроецирована (при центральной проекции нужно z > 0).
    n = vertices.shape[0]
    pts = np.hstack([vertices, np.ones((n, 1))])
    pts = pts @ V                                # видовые координаты [xe ye ze 1]

    if kind == CENTRAL:
        q = pts @ central_matrix(d)              # однородные координаты [X Y Z W]
        w = q[:, 3]                              # W = z / d
        ok = w > 1e-9
        w = np.where(ok, w, 1.0)
        return q[:, :2] / w[:, None], ok

    q = pts @ ortho_matrix()
    return q[:, :2], np.ones(n, dtype=bool)


def draw_solid(solid, kind, params, width, height):
    # Каркасное изображение тела: все рёбра, без удаления невидимых линий.
    size, rho, phi, theta, d = params
    vertices, edges = BUILDERS[solid](size)
    V = view_matrix(rho, phi, theta)
    xy, ok = project(vertices, V, kind, d)

    # центр экрана; ось Y экрана направлена вниз
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    scr = np.column_stack([cx + xy[:, 0], cy - xy[:, 1]])

    img = np.full((height, width, 3), 255, dtype=np.uint8)
    for i, j in edges:
        if ok[i] and ok[j]:
            draw_segment(img, scr[i], scr[j], SOLID_COLORS[solid], thick=True)
    return img


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ЛР №11 — Проективные преобразования (вариант 5)")
        self.resize(1400, 900)

        self.images = {}

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        params = QGridLayout()
        params.setHorizontalSpacing(6)
        params.setVerticalSpacing(8)

        params.addWidget(QLabel("Ширина:"), 0, 0)
        self.edit_w = QLineEdit("500")
        self.edit_w.setFixedWidth(50)
        params.addWidget(self.edit_w, 0, 1)

        params.addWidget(QLabel("Высота:"), 0, 2)
        self.edit_h = QLineEdit("500")
        self.edit_h.setFixedWidth(50)
        params.addWidget(self.edit_h, 0, 3)

        params.addWidget(QLabel("Размер:"), 1, 0)
        self.edit_size = QLineEdit("100")
        self.edit_size.setFixedWidth(50)
        params.addWidget(self.edit_size, 1, 1)

        params.addWidget(QLabel("ρ:"), 1, 2)
        self.edit_rho = QLineEdit("500")
        self.edit_rho.setFixedWidth(50)
        params.addWidget(self.edit_rho, 1, 3)

        params.addWidget(QLabel("φ, °:"), 2, 0)
        self.edit_phi = QLineEdit("60")
        self.edit_phi.setFixedWidth(50)
        params.addWidget(self.edit_phi, 2, 1)

        params.addWidget(QLabel("θ, °:"), 2, 2)
        self.edit_theta = QLineEdit("30")
        self.edit_theta.setFixedWidth(50)
        params.addWidget(self.edit_theta, 2, 3)

        params.addWidget(QLabel("d:"), 3, 0)
        self.edit_d = QLineEdit("500")
        self.edit_d.setFixedWidth(50)
        params.addWidget(self.edit_d, 3, 1)

        self.btn_tetra = QPushButton("Тетраэдр")
        params.addWidget(self.btn_tetra, 0, 4)

        self.btn_octa = QPushButton("Октаэдр")
        params.addWidget(self.btn_octa, 1, 4)

        self.btn_all = QPushButton("Оба тела")
        params.addWidget(self.btn_all, 2, 4)

        self.btn_save_tc = QPushButton("Сохранить (тетраэдр, центральная)")
        params.addWidget(self.btn_save_tc, 0, 5)

        self.btn_save_to = QPushButton("Сохранить (тетраэдр, ортографическая)")
        params.addWidget(self.btn_save_to, 1, 5)

        self.btn_save_oc = QPushButton("Сохранить (октаэдр, центральная)")
        params.addWidget(self.btn_save_oc, 2, 5)

        self.btn_save_oo = QPushButton("Сохранить (октаэдр, ортографическая)")
        params.addWidget(self.btn_save_oo, 3, 5)

        self.lbl_eye = QLabel("Точка наблюдения: -")
        params.addWidget(self.lbl_eye, 0, 6)

        self.lbl_info = QLabel("Тело: -")
        params.addWidget(self.lbl_info, 1, 6)

        root.addLayout(params)

        grid = QGridLayout()

        self.labels = {}
        for r, solid in enumerate(SOLIDS):
            for c, kind in enumerate(PROJECTIONS):
                text = f"{SOLID_NAMES[solid]}, {PROJECTION_NAMES[kind]}"
                lb = self.make_label(text)
                self.labels[(solid, kind)] = lb
                grid.addWidget(lb, r, c)
        root.addLayout(grid, 1)

        self.btn_tetra.clicked.connect(lambda: self.run_solids((TETRAHEDRON,)))
        self.btn_octa.clicked.connect(lambda: self.run_solids((OCTAHEDRON,)))
        self.btn_all.clicked.connect(lambda: self.run_solids(SOLIDS))
        self.btn_save_tc.clicked.connect(lambda: self.on_save(TETRAHEDRON, CENTRAL))
        self.btn_save_to.clicked.connect(lambda: self.on_save(TETRAHEDRON, ORTHO))
        self.btn_save_oc.clicked.connect(lambda: self.on_save(OCTAHEDRON, CENTRAL))
        self.btn_save_oo.clicked.connect(lambda: self.on_save(OCTAHEDRON, ORTHO))

    def make_label(self, text):
        lb = QLabel(text)
        lb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lb.setMinimumSize(300, 300)
        lb.setStyleSheet("QLabel { border: 1px solid #888; }")
        return lb

    def show_image(self, key):
        arr = self.images.get(key)
        if arr is None:
            return
        label = self.labels[key]
        pix = numpy_to_qpixmap(arr)
        label.setPixmap(
            pix.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

    def read_float(self, edit):
        return float(edit.text().replace(",", "."))

    def read_params(self):
        # Возвращает (ширина, высота, (size, rho, phi, theta, d)) или None
        try:
            w = int(self.edit_w.text())
            h = int(self.edit_h.text())
        except ValueError:
            QMessageBox.warning(self, "Ошибка",
                                "Ширина и высота должны быть целыми числами")
            return None
        if not (0 < w <= MAX_CANVAS and 0 < h <= MAX_CANVAS):
            QMessageBox.warning(self, "Ошибка",
                                f"Ширина и высота должны быть от 1 до {MAX_CANVAS}")
            return None

        try:
            size = self.read_float(self.edit_size)
            rho = self.read_float(self.edit_rho)
            phi = self.read_float(self.edit_phi)
            theta = self.read_float(self.edit_theta)
            d = self.read_float(self.edit_d)
        except ValueError:
            QMessageBox.warning(self, "Ошибка",
                                "Размер, ρ, φ, θ и d должны быть числами")
            return None

        if size <= 0 or d <= 0:
            QMessageBox.warning(self, "Ошибка", "Размер и d должны быть больше нуля")
            return None
        if not (0 <= phi <= 180):
            QMessageBox.warning(self, "Ошибка", "Угол φ должен быть от 0 до 180°")
            return None
        # точка наблюдения должна лежать вне сферы, описанной около тела
        # (наибольший радиус - у тетраэдра: size * sqrt(3))
        if rho <= size * math.sqrt(3):
            QMessageBox.warning(self, "Ошибка",
                                "ρ должно быть больше радиуса описанной сферы "
                                f"(Размер * √3 = {size * math.sqrt(3):.1f})")
            return None
        return w, h, (size, rho, phi, theta, d)

    def run_solids(self, solids):
        data = self.read_params()
        if data is None:
            return
        w, h, params = data

        for solid in solids:
            for kind in PROJECTIONS:
                key = (solid, kind)
                self.images[key] = draw_solid(solid, kind, params, w, h)
                self.show_image(key)

        size, rho, phi, theta, d = params
        ex, ey, ez = eye_position(rho, math.radians(phi), math.radians(theta))
        self.lbl_eye.setText(f"Точка наблюдения: ({ex:.1f}; {ey:.1f}; {ez:.1f})")
        names = ", ".join(SOLID_NAMES[s].lower() for s in solids)
        self.lbl_info.setText(f"Тело: {names}")

    def on_save(self, solid, kind):
        arr = self.images.get((solid, kind))
        if arr is None:
            QMessageBox.warning(self, "Внимание", "Нечего сохранять")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", f"result_{solid}_{kind}.png",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)"
        )
        if path:
            numpy_to_qpixmap(arr).save(path)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
