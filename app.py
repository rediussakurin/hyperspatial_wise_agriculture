"""
智慧农业 — 端侧与云端通信模拟 Flask 后端
推扫式 S 形走位 + 逐列压缩/传输/解压
默认端口 5003
"""
import os
import uuid
import numpy as np
import h5py
import scipy.io
from flask import Flask, request, jsonify, render_template

from compression import fit_pca_model, transform_column, precompute_all_columns, fit_and_compress_column
from decompression import inverse_transform_column, inverse_from_column_params

app = Flask(__name__)
app.secret_key = os.urandom(24).hex()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 内存存储
sessions: dict = {}  # session_id → {original, reconstructed, model, rgb_orig, rgb_recon, precomputed_cols, ...}


def _flush_old_uploads(keep=5):
    try:
        mat_files = sorted(
            [f for f in os.listdir(UPLOAD_DIR) if f.endswith('.mat')],
            key=lambda f: os.path.getmtime(os.path.join(UPLOAD_DIR, f)),
        )
        for old in mat_files[:-keep]:
            os.remove(os.path.join(UPLOAD_DIR, old))
    except Exception:
        pass


def load_hsi(filepath: str) -> np.ndarray:
    """加载高光谱 .mat 文件，返回 (B, H, W)。"""
    try:
        mat = scipy.io.loadmat(filepath)
        for key, val in mat.items():
            if key.startswith('__'):
                continue
            arr = np.array(val, dtype=np.float64)
            if arr.ndim == 3:
                return np.transpose(arr, (2, 0, 1))
    except (NotImplementedError, OSError):
        pass
    with h5py.File(filepath, 'r') as f:
        for key in f.keys():
            obj = f[key]
            if isinstance(obj, h5py.Dataset) and len(obj.shape) == 3:
                return np.array(obj, dtype=np.float64)
    raise ValueError("无法在 .mat 文件中找到 3D 高光谱数据")


def normalize_band(band_2d):
    """单频段 min-max 归一化到 0-255。"""
    bmin, bmax = band_2d.min(), band_2d.max()
    if abs(bmax - bmin) < 1e-12:
        return np.zeros_like(band_2d, dtype=np.uint8)
    return ((band_2d - bmin) / (bmax - bmin) * 255).astype(np.uint8)


def make_rgb_pixels(data_3d, r_band, g_band, b_band):
    """(B, H, W) → (H, W, 3) RGB uint8 数组，再转为逐列 RGB 像素列表。"""
    B = data_3d.shape[0]
    r = min(r_band, B - 1)
    g = min(g_band, B - 1)
    b = min(b_band, B - 1)
    ch_r = normalize_band(data_3d[r])
    ch_g = normalize_band(data_3d[g])
    ch_b = normalize_band(data_3d[b])
    return np.stack([ch_r, ch_g, ch_b], axis=-1)  # (H, W, 3)


def column_rgb_pixels(rgb_img, col, direction):
    """从 (H, W, 3) 中取第 col 列的 RGB 像素，按 direction 排序。"""
    H = rgb_img.shape[0]
    strip = rgb_img[:, col, :].copy()  # (H, 3)
    if direction == -1:
        strip = strip[::-1]
    return strip.tolist()  # list of [r,g,b]


# ═══════════════════════════════════════════════════════════════
#  API 端点
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    """上传原始高光谱图像。"""
    if 'file' not in request.files:
        return jsonify({'error': '未接收到文件'}), 400

    file = request.files['file']
    if not file.filename:
        return jsonify({'error': '文件名为空'}), 400

    _flush_old_uploads()
    safe_name = os.path.basename(file.filename)
    mat_path = os.path.join(UPLOAD_DIR, safe_name)
    file.save(mat_path)

    try:
        data = load_hsi(mat_path)
        bands, height, width = data.shape
        file_id = uuid.uuid4().hex

        sessions[file_id] = {
            'data': data,
            'shape': (bands, height, width),
            'mat_path': mat_path,
            'filename': safe_name,
        }

        return jsonify({
            'file_id': file_id,
            'bands': bands,
            'height': height,
            'width': width,
            'filename': safe_name,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/init', methods=['POST'])
def init_scan():
    """初始化扫描：拟合 PCA + 预计算所有列数据。"""
    payload = request.get_json()
    file_id = payload.get('file_id')
    level = payload.get('level', 'light')
    r_band = int(payload.get('r_band', 30))
    g_band = int(payload.get('g_band', 20))
    b_band = int(payload.get('b_band', 10))

    sess = sessions.get(file_id)
    if sess is None:
        return jsonify({'error': '文件会话已过期，请重新上传'}), 400

    data = sess['data']
    bands, height, width = data.shape

    # 确定压缩维数
    k = max(1, int(bands * 0.20))
    k = min(k, bands, height - 1)

    # RGB 全图（原始）
    rgb_orig = make_rgb_pixels(data, r_band, g_band, b_band)  # (H, W, 3)

    # 预计算：逐列独立 PCA 拟合 → 压缩 → 解压
    compressed_stack = np.zeros((width, height, k), dtype=np.float64)
    recon_full = np.zeros((bands, height, width), dtype=np.float64)

    for w in range(width):
        col = data[:, :, w]                                    # (B, H)
        comp, col_model = fit_and_compress_column(col, level)   # 该列独立 PCA
        compressed_stack[w] = comp                             # (H, k)
        recon_full[:, :, w] = inverse_from_column_params(comp, col_model)  # (B, H)

    # RGB 全图（重构）
    rgb_recon = make_rgb_pixels(recon_full, r_band, g_band, b_band)

    # 预计算每列的 RGB 像素数据
    precomputed_cols = []
    for w in range(width):
        direction = 1 if w % 2 == 0 else -1  # S-shape
        orig_px = column_rgb_pixels(rgb_orig, w, direction)
        recon_px = column_rgb_pixels(rgb_recon, w, direction)
        precomputed_cols.append({
            'orig_rgb': orig_px,
            'recon_rgb': recon_px,
            'direction': direction,
        })

    sess.update({
        'reconstructed': recon_full,
        'rgb_orig': rgb_orig,
        'rgb_recon': rgb_recon,
        'compressed_stack': compressed_stack,
        'precomputed': precomputed_cols,
        'params': {'r_band': r_band, 'g_band': g_band, 'b_band': b_band, 'compressed_bands': k},
    })

    return jsonify({
        'file_id': file_id,
        'bands': bands,
        'compressed_bands': k,
        'height': height,
        'width': width,
        'level': level,
    })


@app.route('/column', methods=['GET'])
def get_column():
    """获取指定列的 RGB 数据用于前端逐列绘制。"""
    file_id = request.args.get('sid')
    col = int(request.args.get('col', 0))

    sess = sessions.get(file_id)
    if sess is None:
        return jsonify({'error': '会话过期'}), 400

    precomputed = sess.get('precomputed', [])
    if col < 0 or col >= len(precomputed):
        return jsonify({'error': f'列索引 {col} 超出范围'}), 400

    pc = precomputed[col]
    return jsonify({
        'col': col,
        'direction': pc['direction'],
        'orig_rgb': pc['orig_rgb'],
        'recon_rgb': pc['recon_rgb'],
        'done': col >= len(precomputed) - 1,
    })


@app.route('/columns_all', methods=['GET'])
def columns_all():
    """一次性返回所有列的预计算数据（前端离线动画用）。"""
    file_id = request.args.get('sid')
    sess = sessions.get(file_id)
    if sess is None:
        return jsonify({'error': '会话过期'}), 400

    precomputed = sess.get('precomputed', [])
    # 只返回方向数组 + 两组 RGB，前端自己组装
    all_data = []
    for pc in precomputed:
        all_data.append({
            'direction': pc['direction'],
            'orig_rgb': pc['orig_rgb'],
            'recon_rgb': pc['recon_rgb'],
        })
    return jsonify({
        'width': sess['shape'][2],
        'height': sess['shape'][1],
        'columns': all_data,
    })


@app.route('/spectrum', methods=['POST'])
def spectrum():
    """获取指定像素的原始/重构光谱曲线。"""
    payload = request.get_json()
    file_id = payload.get('file_id')
    x = int(payload.get('x', 0))
    y = int(payload.get('y', 0))

    sess = sessions.get(file_id)
    if sess is None:
        return jsonify({'error': '会话过期'}), 400

    data = sess['data']
    recon = sess.get('reconstructed')
    B, H, W = data.shape

    if x < 0 or x >= W or y < 0 or y >= H:
        return jsonify({'error': f'坐标 ({x},{y}) 超出 ({W}x{H})'}), 400

    result = {
        'x': x, 'y': y,
        'orig_spectrum': [round(float(v), 6) for v in data[:, y, x]],
    }
    if recon is not None:
        result['recon_spectrum'] = [round(float(v), 6) for v in recon[:, y, x]]

    # 压缩后的主成分值（k 维）
    comp_stack = sess.get('compressed_stack')
    if comp_stack is not None:
        k = comp_stack.shape[2]
        result['comp_spectrum'] = [round(float(v), 6) for v in comp_stack[x, y, :]]

    return jsonify(result)


# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5003, debug=True)
