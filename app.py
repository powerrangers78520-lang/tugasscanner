import json
import logging
import os
import re
import time
import uuid

import cv2
import numpy as np
from flask import (
    Flask,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError,
)


# =========================================================
# KONFIGURASI APLIKASI
# =========================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

UPLOAD_FOLDER = os.path.join(STATIC_DIR, "uploads")
PROCESSED_FOLDER = os.path.join(STATIC_DIR, "processed")
PDF_FOLDER = os.path.join(STATIC_DIR, "pdf")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "MPO"}
ALLOWED_METHODS = {"color", "grayscale", "bw", "enhance"}
ALLOWED_CROP_MODES = {"auto", "manual"}

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_DETECTION_DIMENSION = 1600
FILE_TTL_SECONDS = 2 * 60 * 60  # Hapus file sementara > 2 jam
MIN_CANDIDATE_SCORE = 0.42

DOWNLOAD_FILENAME_RE = re.compile(r"^[0-9a-f]{32}_scan\.(png|pdf)$")

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

for folder in (UPLOAD_FOLDER, PROCESSED_FOLDER, PDF_FOLDER):
    os.makedirs(folder, exist_ok=True)


# =========================================================
# UTILITAS FILE & CLEANUP
# =========================================================

def allowed_file(filename):
    if not filename or "." not in filename:
        return False
    extension = filename.rsplit(".", 1)[1].lower()
    return extension in ALLOWED_EXTENSIONS


def cleanup_old_files(ttl_seconds=FILE_TTL_SECONDS):
    """Membersihkan file lama di folder sementara secara best-effort."""
    cutoff = time.time() - ttl_seconds
    for folder in (UPLOAD_FOLDER, PROCESSED_FOLDER, PDF_FOLDER):
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if not entry.is_file():
                        continue
                    try:
                        if entry.stat().st_mtime < cutoff:
                            os.remove(entry.path)
                    except OSError:
                        pass
        except OSError:
            pass


def remove_files_quietly(*paths):
    for path in paths:
        if not path:
            continue
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            app.logger.warning("Gagal menghapus file: %s", path)


# =========================================================
# MEMBACA GAMBAR
# =========================================================

def read_image(path):
    try:
        with Image.open(path) as pil_image:
            if pil_image.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Format file gambar tidak didukung (hanya JPG/PNG).")

            width, height = pil_image.size
            if width <= 0 or height <= 0:
                raise ValueError("Dimensi gambar tidak valid.")

            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    "Resolusi gambar terlalu besar. Maksimal 40 megapiksel."
                )

            pil_image = ImageOps.exif_transpose(pil_image)
            pil_image.load()
            rgb = np.asarray(pil_image.convert("RGB"))
    except Image.DecompressionBombError:
        raise ValueError(
            "Resolusi gambar terlalu besar. Maksimal 40 megapiksel."
        )
    except UnidentifiedImageError:
        raise ValueError("File yang diunggah bukan gambar yang valid.")

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# =========================================================
# URUTKAN & PARSE EMPAT TITIK SUDUT
# =========================================================

def parse_corners_payload(raw_corners):
    """Mendukung format [[x, y], ...] atau [{'x': x, 'y': y}, ...]."""
    if not isinstance(raw_corners, list) or len(raw_corners) != 4:
        raise ValueError("Diperlukan tepat empat titik sudut.")

    parsed = []
    for item in raw_corners:
        if isinstance(item, dict) and "x" in item and "y" in item:
            parsed.append([float(item["x"]), float(item["y"])])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            parsed.append([float(item[0]), float(item[1])])
        else:
            raise ValueError("Format koordinat titik sudut tidak valid.")

    return np.asarray(parsed, dtype=np.float32)


def order_points(points):
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Diperlukan tepat empat titik sudut.")

    if not np.isfinite(points).all():
        raise ValueError("Koordinat sudut tidak valid.")

    center = np.mean(points, axis=0)
    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0],
    )
    ordered = points[np.argsort(angles)]

    # Pastikan urutan searah jarum jam pada koordinat gambar (y mengarah ke bawah).
    x = ordered[:, 0]
    y = ordered[:, 1]
    signed_area = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0:
        ordered = ordered[::-1]

    # Putar agar indeks 0 adalah titik kiri-atas (TL) -> urutan pasti [TL, TR, BR, BL].
    start = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -start, axis=0)

    return ordered.astype(np.float32)


# =========================================================
# VALIDASI EMPAT TITIK SUDUT & KONTUR
# =========================================================

def validate_quad(points, image_shape, min_area_ratio=0.04, max_area_ratio=0.985):
    try:
        points = order_points(points)
    except (ValueError, TypeError):
        return False

    img_h, img_w = image_shape[:2]
    image_area = float(img_h * img_w)
    if image_area <= 0:
        return False

    min_side = max(28.0, min(img_w, img_h) * 0.06)
    tl, tr, br, bl = points

    width_top = float(np.linalg.norm(tr - tl))
    width_bottom = float(np.linalg.norm(br - bl))
    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))

    if min(width_top, width_bottom, height_left, height_right) < min_side:
        return False

    # Hindari trapesium ekstrem yang bukan perspektif wajar dokumen/kartu.
    if max(width_top, width_bottom) / max(min(width_top, width_bottom), 1.0) > 2.6:
        return False
    if max(height_left, height_right) / max(min(height_left, height_right), 1.0) > 2.6:
        return False

    contour = points.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour):
        return False

    area = float(cv2.contourArea(contour))
    area_ratio = area / image_area
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return False

    # Cegah bingkai luar gambar terdeteksi sebagai dokumen ketika semua sudut menempel tepi.
    margin = 2.5
    border_points = sum(
        1
        for px, py in points
        if px <= margin or py <= margin or px >= (img_w - 1 - margin) or py >= (img_h - 1 - margin)
    )
    if border_points == 4 and area_ratio > 0.96:
        return False

    # Validasi sudut internal mendekati 90 derajat (rentang 50° - 130°).
    for i in range(4):
        p_prev = points[(i - 1) % 4]
        p_curr = points[i]
        p_next = points[(i + 1) % 4]

        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        norm1 = float(np.linalg.norm(v1))
        norm2 = float(np.linalg.norm(v2))
        if norm1 == 0.0 or norm2 == 0.0:
            return False

        cos_angle = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
        angle_deg = float(np.degrees(np.arccos(cos_angle)))
        if angle_deg < 50.0 or angle_deg > 130.0:
            return False

    return True


def is_valid_contour(contour, image_area):
    area = float(cv2.contourArea(contour))
    if area < image_area * 0.04 or area > image_area * 0.985:
        return False

    perimeter = float(cv2.arcLength(contour, True))
    return perimeter > 0.0


# =========================================================
# PREPROCESSING & PETA GRADIEN / WARNA LATAR
# =========================================================

def _auto_canny(channel, kernel_small, kernel_large, sigma=0.33):
    median = float(np.median(channel))
    lower = int(max(10, (1.0 - sigma) * median))
    upper = int(min(255, max(lower + 30, (1.0 + sigma) * median)))
    edges = cv2.Canny(channel, lower, upper)
    edges = cv2.dilate(edges, kernel_small, iterations=1)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_large, iterations=1)


def _border_distance_mask(lab_image, kernel_large):
    """Segmentasi objek berdasarkan perbedaan warna CIELAB terhadap latar tepi foto."""
    h, w = lab_image.shape[:2]
    strip = max(4, min(14, min(h, w) // 40))

    border_pixels = np.concatenate(
        [
            lab_image[:strip, :, :].reshape(-1, 3),
            lab_image[-strip:, :, :].reshape(-1, 3),
            lab_image[:, :strip, :].reshape(-1, 3),
            lab_image[:, -strip:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(border_pixels, axis=0).astype(np.float32)

    diff = lab_image.astype(np.float32) - bg_lab[None, None, :]
    # Beri bobot sedikit lebih tinggi pada perbedaan warna (a, b) dibanding pencahayaan (L)
    # agar bayangan pada meja tidak ikut terbaca sebagai objek.
    dist = np.sqrt(
        (diff[:, :, 0] * 0.75) ** 2
        + (diff[:, :, 1] * 1.25) ** 2
        + (diff[:, :, 2] * 1.25) ** 2
    )
    max_dist = float(np.percentile(dist, 99.0))
    if max_dist <= 1e-3:
        return None

    dist_u8 = np.clip((dist / max_dist) * 255.0, 0, 255).astype(np.uint8)
    dist_u8 = cv2.GaussianBlur(dist_u8, (5, 5), 0)
    _, fg_mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_large, iterations=1)
    return fg_mask


def prepare_detection_images(image):
    h, w = image.shape[:2]
    text_kernel_size = max(5, (min(h, w) // 120) | 1)
    text_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (text_kernel_size, text_kernel_size)
    )
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_large = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    # Citra asli yang diperhalus (bagus untuk objek gelap atau berwarna di atas latar terang).
    smooth_bgr = cv2.bilateralFilter(image, 7, 50, 50)
    smooth_lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2LAB)

    # Citra dengan teks gelap terhapus (bagus untuk kertas/dokumen berisi banyak tulisan).
    clean_bgr = cv2.morphologyEx(smooth_bgr, cv2.MORPH_CLOSE, text_kernel, iterations=2)
    clean_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    raw_gray = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2GRAY)

    lab = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    sat_ch = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]

    detection_images = []

    # 1. Segmentasi warna latar-ke-objek (kuat untuk kartu, foto, buku, & kertas pada segala latar).
    fg_mask = _border_distance_mask(smooth_lab, kernel_large)
    if fg_mask is not None:
        detection_images.append(fg_mask)

    # 2. Gabungan tepi multi-kanal pada citra bebas-teks.
    edge_gray = _auto_canny(clean_gray, kernel_small, kernel_large)
    edge_l = _auto_canny(l_ch, kernel_small, kernel_large)
    edge_a = _auto_canny(a_ch, kernel_small, kernel_large)
    edge_b = _auto_canny(b_ch, kernel_small, kernel_large)
    edge_s = _auto_canny(sat_ch, kernel_small, kernel_large)

    combined_edges = cv2.bitwise_or(edge_gray, edge_l)
    combined_edges = cv2.bitwise_or(combined_edges, edge_a)
    combined_edges = cv2.bitwise_or(combined_edges, edge_b)
    combined_edges = cv2.bitwise_or(combined_edges, edge_s)
    combined_edges = cv2.morphologyEx(
        combined_edges, cv2.MORPH_CLOSE, kernel_large, iterations=2
    )

    detection_images.append(edge_gray)
    detection_images.append(combined_edges)

    # 3. Canny pada gray halus asli (penting bila objek gelap berukuran kecil/berwarna kontras).
    raw_edges = _auto_canny(raw_gray, kernel_small, kernel_large)
    detection_images.append(raw_edges)

    # 4. Canny sensitif untuk batas kertas putih di atas latar terang.
    sensitive_edges = cv2.Canny(clean_gray, 25, 90)
    sensitive_edges = cv2.dilate(sensitive_edges, kernel_small, iterations=1)
    sensitive_edges = cv2.morphologyEx(
        sensitive_edges, cv2.MORPH_CLOSE, kernel_large, iterations=2
    )
    detection_images.append(sensitive_edges)

    # 5. Otsu Thresholding (mendukung dokumen terang maupun gelap).
    _, otsu = cv2.threshold(
        clean_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    for threshold_img in (otsu, cv2.bitwise_not(otsu)):
        closed = cv2.morphologyEx(
            threshold_img, cv2.MORPH_CLOSE, kernel_large, iterations=2
        )
        detection_images.append(closed)

    # 6. Adaptive Thresholding untuk pencahayaan tidak merata.
    block_size = max(21, (min(h, w) // 25) | 1)
    adaptive = cv2.adaptiveThreshold(
        clean_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        8,
    )
    detection_images.append(
        cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel_large, iterations=2)
    )

    return detection_images, clean_bgr, smooth_lab


def compute_gradient_map(clean_bgr):
    """Peta magnitudo gradien multi-kanal CIELAB untuk menilai tepi warna & kecerahan nyata."""
    lab = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    def channel_mag(ch, weight=1.0):
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy) * weight

    mag = np.maximum.reduce([
        channel_mag(l_ch, 1.0),
        channel_mag(a_ch, 1.5),
        channel_mag(b_ch, 1.5),
    ])
    max_val = float(np.percentile(mag, 99.5))
    if max_val <= 1e-6:
        return np.zeros(clean_bgr.shape[:2], dtype=np.float32)
    return np.clip(mag / max_val, 0.0, 1.0)


def _edge_gradient_support(points, grad_map, samples_per_edge=36):
    h, w = grad_map.shape[:2]
    total_samples = []

    for i in range(4):
        p1 = points[i]
        p2 = points[(i + 1) % 4]
        ts = np.linspace(0.05, 0.95, samples_per_edge, dtype=np.float32)[:, None]
        pts = p1[None, :] * (1.0 - ts) + p2[None, :] * ts
        xs = np.clip(np.round(pts[:, 0]).astype(int), 1, w - 2)
        ys = np.clip(np.round(pts[:, 1]).astype(int), 1, h - 2)

        local_max = np.maximum.reduce([
            grad_map[ys, xs],
            grad_map[ys - 1, xs],
            grad_map[ys + 1, xs],
            grad_map[ys, xs - 1],
            grad_map[ys, xs + 1],
        ])
        total_samples.append(local_max)

    all_vals = np.concatenate(total_samples)
    strong_fraction = float(np.mean(all_vals > 0.16))
    mean_strength = float(np.mean(all_vals))
    return 0.6 * strong_fraction + 0.4 * mean_strength


def _border_contrast_score(points, lab_image, samples_per_edge=24):
    """Mengukur perbedaan warna antara sisi dalam dan luar tepi quad."""
    h, w = lab_image.shape[:2]
    center = np.mean(points, axis=0)
    offset = max(4.0, min(10.0, min(h, w) * 0.012))

    edge_diffs = []
    for i in range(4):
        p1 = points[i]
        p2 = points[(i + 1) % 4]
        edge_vec = p2 - p1
        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len < 10.0:
            return 0.0

        # Normal ke arah luar dari pusat quad.
        normal = np.array([-edge_vec[1], edge_vec[0]], dtype=np.float32) / edge_len
        mid = 0.5 * (p1 + p2)
        if np.dot(normal, mid - center) < 0:
            normal = -normal

        ts = np.linspace(0.1, 0.9, samples_per_edge, dtype=np.float32)[:, None]
        base = p1[None, :] * (1.0 - ts) + p2[None, :] * ts
        inner = base - normal[None, :] * offset
        outer = base + normal[None, :] * offset

        ix = np.clip(np.round(inner[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.round(inner[:, 1]).astype(int), 0, h - 1)
        ox = np.clip(np.round(outer[:, 0]).astype(int), 0, w - 1)
        oy = np.clip(np.round(outer[:, 1]).astype(int), 0, h - 1)

        lab_in = lab_image[iy, ix].astype(np.float32)
        lab_out = lab_image[oy, ox].astype(np.float32)
        delta_e = np.linalg.norm(lab_in - lab_out, axis=1)
        edge_diffs.append(float(np.median(delta_e)))

    # Skor tinggi bila seluruh tepi memisahkan area dalam vs luar dengan jelas.
    min_edge_contrast = min(edge_diffs)
    mean_edge_contrast = float(np.mean(edge_diffs))
    return min(1.0, (0.5 * min_edge_contrast + 0.5 * mean_edge_contrast) / 38.0)


# =========================================================
# SKOR KANDIDAT OBJEK
# =========================================================

def calculate_candidate_score(points, image_area, grad_map=None, lab_image=None):
    points = order_points(points)
    contour = points.reshape((-1, 1, 2))
    area = float(cv2.contourArea(contour))
    if area <= 0.0:
        return 0.0

    tl, tr, br, bl = points
    width = (float(np.linalg.norm(tr - tl)) + float(np.linalg.norm(br - bl))) / 2.0
    height = (float(np.linalg.norm(bl - tl)) + float(np.linalg.norm(br - tr))) / 2.0

    if width <= 0.0 or height <= 0.0:
        return 0.0

    ratio = max(width, height) / min(width, height)
    if ratio > 3.5:
        return 0.0

    area_score = min(area / image_area, 1.0)
    rectangularity = min(area / max(width * height, 1.0), 1.0)

    angle_errors = []
    for i in range(4):
        v1 = points[(i - 1) % 4] - points[i]
        v2 = points[(i + 1) % 4] - points[i]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom <= 0.0:
            return 0.0
        ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))
        angle_errors.append(abs(ang - 90.0))

    angle_score = max(0.0, 1.0 - (float(np.mean(angle_errors)) / 35.0))
    edge_score = _edge_gradient_support(points, grad_map) if grad_map is not None else 0.5
    contrast_score = (
        _border_contrast_score(points, lab_image) if lab_image is not None else 0.5
    )

    return (
        (area_score * 0.32)
        + (edge_score * 0.28)
        + (contrast_score * 0.20)
        + (rectangularity * 0.10)
        + (angle_score * 0.10)
    )


# =========================================================
# EKSTRAKSI QUAD (TERMASUK SUDUT MELENGKUNG / TERPOTONG)
# =========================================================

def _intersect_lines(p1, p2, p3, p4):
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])
    x4, y4 = float(p4[0]), float(p4[1])

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-4:
        return None

    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return np.array([px, py], dtype=np.float32)


def _quad_from_dominant_edges(polygon, shape_area, image_shape):
    """Membentuk 4 sudut dari 4 sisi terpanjang pada poligon 5-10 titik (mis. kartu bersudut tumpul)."""
    pts = polygon.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    if n < 5 or n > 10:
        return None

    edges = []
    total_perimeter = 0.0
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        length = float(np.linalg.norm(p2 - p1))
        total_perimeter += length
        edges.append((length, i, p1, p2))

    if total_perimeter <= 0.0:
        return None

    # Ambil 4 sisi terpanjang; harus mendominasi keliling agar lingkaran/oval tidak diubah jadi kotak.
    top_four = sorted(edges, key=lambda item: item[0], reverse=True)[:4]
    if top_four[-1][0] <= 0.0:
        return None
    if sum(item[0] for item in top_four) / total_perimeter < 0.72:
        return None

    top_four.sort(key=lambda item: item[1])

    img_h, img_w = image_shape[:2]
    margin_x = img_w * 0.08
    margin_y = img_h * 0.08

    corners = []
    for k in range(4):
        _, _, a1, a2 = top_four[k]
        _, _, b1, b2 = top_four[(k + 1) % 4]
        inter = _intersect_lines(a1, a2, b1, b2)
        if inter is None:
            return None
        if (
            inter[0] < -margin_x
            or inter[0] > img_w - 1 + margin_x
            or inter[1] < -margin_y
            or inter[1] > img_h - 1 + margin_y
        ):
            return None
        inter[0] = np.clip(inter[0], 0, img_w - 1)
        inter[1] = np.clip(inter[1], 0, img_h - 1)
        corners.append(inter)

    quad = np.asarray(corners, dtype=np.float32)
    quad_area = float(cv2.contourArea(quad.reshape((-1, 1, 2))))
    if quad_area <= 0.0 or (shape_area / quad_area) < 0.85:
        return None

    return quad


def _extract_quad_from_shape(shape, image_shape):
    perimeter = float(cv2.arcLength(shape, True))
    if perimeter <= 0.0:
        return None

    for epsilon_factor in (0.01, 0.015, 0.02, 0.025, 0.03, 0.04):
        approx = cv2.approxPolyDP(shape, epsilon_factor * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)

    # Jika bersudut tumpul (KTP, kartu, buku), poligon 5-10 titik direkonstruksi ke 4 sudut.
    shape_area = float(cv2.contourArea(shape))
    for epsilon_factor in (0.01, 0.015, 0.02):
        approx = cv2.approxPolyDP(shape, epsilon_factor * perimeter, True)
        if 5 <= len(approx) <= 10:
            reconstructed = _quad_from_dominant_edges(approx, shape_area, image_shape)
            if reconstructed is not None:
                return reconstructed

    return None


def find_document_corners(image):
    original_height, original_width = image.shape[:2]
    scale = min(
        1.0,
        MAX_DETECTION_DIMENSION / max(original_width, original_height),
    )

    if scale < 1.0:
        resized = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    else:
        resized = image.copy()

    height, width = resized.shape[:2]
    image_area = float(width * height)

    detection_images, clean_bgr, smooth_lab = prepare_detection_images(resized)
    grad_map = compute_gradient_map(clean_bgr)

    best_corners = None
    best_score = 0.0

    for detection in detection_images:
        contours, _ = cv2.findContours(
            detection, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for contour in contours[:30]:
            if not is_valid_contour(contour, image_area):
                continue

            quad = _extract_quad_from_shape(contour, resized.shape)
            if quad is None:
                hull = cv2.convexHull(contour)
                if is_valid_contour(hull, image_area):
                    quad = _extract_quad_from_shape(hull, resized.shape)

            if quad is None:
                continue

            candidate = order_points(quad)
            if not validate_quad(candidate, resized.shape):
                continue

            score = calculate_candidate_score(
                candidate, image_area, grad_map, smooth_lab
            )
            if score > best_score:
                best_score = score
                best_corners = candidate

    if best_corners is None or best_score < MIN_CANDIDATE_SCORE:
        return None

    if scale < 1.0:
        best_corners = best_corners / scale

    best_corners[:, 0] = np.clip(best_corners[:, 0], 0, original_width - 1)
    best_corners[:, 1] = np.clip(best_corners[:, 1], 0, original_height - 1)
    return order_points(best_corners)


# =========================================================
# PERSPECTIVE CORRECTION
# =========================================================

def correct_perspective(image, points):
    image_height, image_width = image.shape[:2]
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Empat titik sudut wajib diisi.")

    if not np.isfinite(points).all():
        raise ValueError("Koordinat sudut tidak valid.")

    points = points.copy()
    points[:, 0] = np.clip(points[:, 0], 0, image_width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, image_height - 1)
    points = order_points(points)

    contour = points.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < 100.0:
        raise ValueError("Titik sudut tidak membentuk bidang segiempat yang valid.")

    tl, tr, br, bl = points

    width_top = float(np.linalg.norm(tr - tl))
    width_bottom = float(np.linalg.norm(br - bl))
    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))

    output_width = int(round(max(width_top, width_bottom)))
    output_height = int(round(max(height_left, height_right)))

    if output_width < 50 or output_height < 50:
        raise ValueError("Area objek terlalu kecil.")

    if output_width * output_height > MAX_IMAGE_PIXELS:
        shrink = np.sqrt(MAX_IMAGE_PIXELS / float(output_width * output_height))
        output_width = max(50, int(output_width * shrink))
        output_height = max(50, int(output_height * shrink))

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(points, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


# =========================================================
# AUTO CROP OBJEK
# =========================================================

def auto_crop_document(image):
    corners = find_document_corners(image)
    if corners is None:
        return image.copy(), False, None

    try:
        cropped = correct_perspective(image, corners)
        return cropped, True, corners.tolist()
    except (ValueError, cv2.error) as exc:
        app.logger.warning("Auto crop gagal: %s", exc)
        return image.copy(), False, None


# =========================================================
# FILTER GAMBAR (OPTIMAL UNTUK HASIL SCAN BERSIH SEPERTI SCANNER)
# =========================================================

def _estimate_paper_background(channel):
    """Estimasi latar kertas secara cepat & independen terhadap resolusi."""
    h, w = channel.shape[:2]
    target_max = 360.0
    scale = min(1.0, target_max / max(h, w))

    if scale < 1.0:
        small = cv2.resize(
            channel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    else:
        small = channel

    sh, sw = small.shape[:2]
    morph_size = max(11, (min(sh, sw) // 18) | 1)
    morph_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_size, morph_size)
    )
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, morph_kernel)

    blur_size = max(15, (min(sh, sw) // 10) | 1)
    bg_small = cv2.GaussianBlur(bg_small, (blur_size, blur_size), 0)

    if scale < 1.0:
        bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg_full = bg_small

    return np.maximum(bg_full, 1)


def _unsharp_mask(image, amount=0.4, radius=1.5):
    blurred = cv2.GaussianBlur(image, (0, 0), radius)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def apply_filter(image, method):
    if method == "color":
        return image.copy()

    h, w = image.shape[:2]
    min_dim = min(h, w)

    if method == "grayscale":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        bg = _estimate_paper_background(gray)
        normalized = cv2.divide(gray, bg, scale=255)
        blended = cv2.addWeighted(normalized, 0.75, gray, 0.25, 0)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        return clahe.apply(blended)

    if method == "bw":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        bg = _estimate_paper_background(gray)
        normalized = cv2.divide(gray, bg, scale=255)
        normalized = _unsharp_mask(normalized, amount=0.35, radius=1.2)
        smoothed = cv2.GaussianBlur(normalized, (3, 3), 0)

        block_size = max(15, min(65, (min_dim // 40) | 1))
        return cv2.adaptiveThreshold(
            smoothed,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            10,
        )

    if method == "enhance":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        bg_l = _estimate_paper_background(l_ch)
        l_norm = cv2.divide(l_ch, bg_l, scale=252)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_norm)
        l_enhanced = _unsharp_mask(l_enhanced, amount=0.4, radius=1.2)

        a_boost = np.clip(128.0 + (a_ch.astype(np.float32) - 128.0) * 1.15, 0, 255).astype(np.uint8)
        b_boost = np.clip(128.0 + (b_ch.astype(np.float32) - 128.0) * 1.15, 0, 255).astype(np.uint8)

        merged_lab = cv2.merge([l_enhanced, a_boost, b_boost])
        return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    raise ValueError("Filter tidak tersedia.")


# =========================================================
# SIMPAN HASIL PNG & MEMBUAT PDF
# =========================================================

def save_png(image, path):
    success = cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise ValueError("Gagal menyimpan hasil PNG.")


def create_pdf(image_path, pdf_path):
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        dpi = max(72.0, min(300.0, max(width, height) / 11.69))
        rgb_image.save(pdf_path, "PDF", resolution=dpi)


# =========================================================
# HALAMAN UTAMA
# =========================================================

@app.route("/", methods=["GET", "POST"])
def index():
    original_image = None
    processed_image = None
    download_file = None
    pdf_file = None
    error = None
    status_message = None
    selected_method = "bw"
    detected_corners = None

    if request.method == "POST":
        cleanup_old_files()
        uploaded = request.files.get("document")

        if uploaded is None or not uploaded.filename:
            error = "Silakan pilih foto dokumen terlebih dahulu."
        elif not allowed_file(uploaded.filename):
            error = "Format file harus JPG, JPEG, atau PNG."
        else:
            extension = uploaded.filename.rsplit(".", 1)[1].lower()
            file_id = uuid.uuid4().hex

            original_name = f"{file_id}.{extension}"
            output_name = f"{file_id}_scan.png"
            pdf_name = f"{file_id}_scan.pdf"

            original_path = os.path.join(UPLOAD_FOLDER, original_name)
            output_path = os.path.join(PROCESSED_FOLDER, output_name)
            pdf_path = os.path.join(PDF_FOLDER, pdf_name)

            selected_method = request.form.get("method", "bw")
            if selected_method not in ALLOWED_METHODS:
                selected_method = "bw"

            crop_mode = request.form.get("crop_mode", "auto")
            if crop_mode not in ALLOWED_CROP_MODES:
                crop_mode = "auto"

            corners_json = request.form.get("corners", "").strip()

            try:
                uploaded.save(original_path)

                if not os.path.isfile(original_path) or os.path.getsize(original_path) == 0:
                    raise ValueError("File gambar kosong.")

                image = read_image(original_path)

                if crop_mode == "manual":
                    if not corners_json:
                        raise ValueError("Empat titik sudut manual belum dipilih.")
                    try:
                        raw_corners = json.loads(corners_json)
                    except (json.JSONDecodeError, TypeError):
                        raise ValueError("Data titik sudut tidak valid.")

                    corners = parse_corners_payload(raw_corners)
                    document = correct_perspective(image, corners)
                    detected_corners = order_points(corners).tolist()
                    status_message = "Crop manual berhasil."
                else:
                    document, detected, detected_corners = auto_crop_document(image)
                    if detected:
                        status_message = (
                            "Auto Crop berhasil. Objek terdeteksi dan perspektif diperbaiki."
                        )
                    else:
                        status_message = (
                            "Batas kertas tidak terdeteksi otomatis dengan jelas. "
                            "Gambar diproses utuh (silakan gunakan crop manual jika perlu)."
                        )

                result = apply_filter(document, selected_method)
                save_png(result, output_path)
                create_pdf(output_path, pdf_path)

                original_image = url_for("static", filename=f"uploads/{original_name}")
                processed_image = url_for("static", filename=f"processed/{output_name}")
                download_file = output_name
                pdf_file = pdf_name

            except (ValueError, OSError, cv2.error, Image.DecompressionBombError) as exc:
                remove_files_quietly(original_path, output_path, pdf_path)
                app.logger.exception("Kesalahan pemrosesan gambar.")
                error = str(exc) or "Terjadi kesalahan saat memproses gambar."

    return render_template(
        "index.html",
        original_image=original_image,
        processed_image=processed_image,
        download_file=download_file,
        pdf_file=pdf_file,
        error=error,
        status_message=status_message,
        selected_method=selected_method,
        detected_corners=detected_corners,
    )


# =========================================================
# API PREVIEW DETEKSI SUDUT OTOMATIS (OPSIONAL)
# =========================================================

@app.route("/detect-corners", methods=["POST"])
def detect_corners_api():
    uploaded = request.files.get("document")
    if uploaded is None or not uploaded.filename or not allowed_file(uploaded.filename):
        return {"detected": False, "corners": None, "error": "Gambar tidak valid."}, 400

    temp_path = os.path.join(UPLOAD_FOLDER, f"tmp_{uuid.uuid4().hex}.img")
    try:
        uploaded.save(temp_path)
        image = read_image(temp_path)
        corners = find_document_corners(image)
        if corners is None:
            return {"detected": False, "corners": None}
        return {"detected": True, "corners": corners.tolist()}
    except (ValueError, OSError, cv2.error, Image.DecompressionBombError) as exc:
        return {"detected": False, "corners": None, "error": str(exc)}, 400
    finally:
        remove_files_quietly(temp_path)


# =========================================================
# DOWNLOAD
# =========================================================

@app.route("/download/<filename>")
def download(filename):
    if os.path.basename(filename) != filename or not DOWNLOAD_FILENAME_RE.match(filename):
        return "Nama file tidak valid.", 400

    if filename.endswith("_scan.png"):
        folder = PROCESSED_FOLDER
        download_name = "hasil_scan.png"
    elif filename.endswith("_scan.pdf"):
        folder = PDF_FOLDER
        download_name = "hasil_scan.pdf"
    else:
        return "Format file tidak diizinkan.", 400

    file_path = os.path.join(folder, filename)
    if not os.path.isfile(file_path):
        return "File tidak ditemukan.", 404

    return send_from_directory(
        folder, filename, as_attachment=True, download_name=download_name
    )


# =========================================================
# ERROR HANDLERS
# =========================================================

@app.errorhandler(413)
def file_too_large(error):
    return (
        render_template(
            "index.html",
            error="Ukuran gambar maksimal 10 MB.",
            selected_method="bw",
        ),
        413,
    )


@app.errorhandler(404)
def page_not_found(error):
    return "Halaman tidak ditemukan.", 404


# =========================================================
# JALANKAN APLIKASI
# =========================================================

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    print("=" * 55)
    print("ScanDok Pro - Document & Object Scanner")
    print("Fitur: Auto Crop + Perspective Correction")
    print("Buka browser: http://127.0.0.1:5000")
    print("=" * 55)
    app.run(host="127.0.0.1", port=5000, debug=debug_mode)