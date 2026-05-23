"""
智慧农业 — 端侧压缩模块（列级 PCA）
适配推扫式逐列扫描场景：先在全图上拟合 PCA 模型，再逐列变换。
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Optional, Tuple


# ═══════════════════════════════════════════════════════════════
#  压缩倍率
# ═══════════════════════════════════════════════════════════════

COMPRESSION_LEVELS = {
    "high_fidelity": {"label": "高保真", "band_ratio": 0.50},
    "quality":       {"label": "优质", "band_ratio": 0.35},
    "light":         {"label": "轻度", "band_ratio": 0.20},
    "standard":      {"label": "标准", "band_ratio": 0.10},
    "deep":          {"label": "深度", "band_ratio": 0.05},
    "extreme":       {"label": "极限", "band_ratio": 0.03},
}


# ═══════════════════════════════════════════════════════════════
#  PCA 模型拟合（在全图上进行一次）
# ═══════════════════════════════════════════════════════════════

def fit_pca_model(
    data: np.ndarray,          # (B, H, W) 全图
    level: str = "light",       # 压缩程度
    custom_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """
    在全图上拟合 PCA + StandardScaler。

    data: (B, H, W)
    level: 压缩程度
    custom_ratio: 自定义压缩比率（0.01~0.60），level="custom" 时生效

    返回 model dict:
      - scaler: StandardScaler 对象
      - pca: PCA 对象
      - n_components: int
      - original_bands: int
      - method: "pca"
      - pca_components: (k, B)
      - pca_mean: (B,)
      - scaler_mean: (B,)
      - scaler_scale: (B,)
    """
    bands, height, width = data.shape

    # 确定压缩维数
    if level == "custom":
        ratio = custom_ratio or 0.20
        k = max(1, int(bands * ratio))
    else:
        cfg = COMPRESSION_LEVELS.get(level, COMPRESSION_LEVELS["light"])
        k = max(1, int(bands * cfg["band_ratio"]))
    k = min(k, bands)

    # 展平：(B, H*W) → 每列是一个波段的所有像素
    flat = data.reshape(bands, -1)  # (B, pixels)

    # StandardScaler: 对每个波段标准化
    scaler = StandardScaler()
    flat_std = scaler.fit_transform(flat.T).T  # (B, pixels) 标准化后

    # PCA
    pca = PCA(n_components=k)
    pca.fit(flat_std.T)  # 输入 (pixels, B)

    model = {
        'scaler': scaler,
        'pca': pca,
        'n_components': k,
        'original_bands': bands,
        'method': 'pca',
        'pca_components': pca.components_,    # (k, B)
        'pca_mean': pca.mean_,                 # (B,)
        'scaler_mean': scaler.mean_,           # (B,)
        'scaler_scale': scaler.scale_,         # (B,)
    }
    return model


# ═══════════════════════════════════════════════════════════════
#  逐列压缩变换
# ═══════════════════════════════════════════════════════════════

def transform_column(
    column: np.ndarray,       # (B, H) 单列原始数据
    model: Dict[str, Any],
) -> np.ndarray:
    """
    使用预拟合的 PCA 模型压缩单列数据。

    column: (B, H)  一个空间列，B 个波段，H 个像素高
    model: fit_pca_model 返回的模型

    返回: (H, k)  压缩后的列数据（k 个主成分）
    """
    scaler = model['scaler']
    pca = model['pca']

    # column: (B, H) → 转置为 (H, B)
    col_T = column.T.astype(np.float64)

    # 标准化（使用全图拟合的 scaler）
    col_std = scaler.transform(col_T)  # (H, B)

    # PCA 投影
    col_pca = pca.transform(col_std)   # (H, k)

    return col_pca


# ═══════════════════════════════════════════════════════════════
#  逐列独立压缩（每列自己拟合 PCA，不借助全图信息）
# ═══════════════════════════════════════════════════════════════

def fit_and_compress_column(
    column: np.ndarray,       # (B, H) 单列原始数据
    level: str = "light",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    在单列数据上独立拟合 PCA + StandardScaler，然后压缩。

    column: (B, H)  一列的所有波段像素
    level: 压缩程度

    返回: (compressed, column_model)
      compressed: (H, k) 压缩数据
      column_model: dict
        - pca_components: (k, B)
        - pca_mean: (B,)
        - scaler_mean: (B,)
        - scaler_scale: (B,)
        - n_components: int
    """
    bands, height = column.shape

    # 确定压缩维数
    if level == "custom":
        k = max(1, int(bands * 0.20))
    else:
        cfg = COMPRESSION_LEVELS.get(level, COMPRESSION_LEVELS["light"])
        k = max(1, int(bands * cfg["band_ratio"]))
    k = min(k, bands, height - 1)  # 不能超过样本数

    # (B, H) → (H, B)：每行一个像素，每列一个波段
    col_T = column.T.astype(np.float64)

    scaler = StandardScaler()
    col_std = scaler.fit_transform(col_T)

    pca = PCA(n_components=k)
    col_pca = pca.fit_transform(col_std)

    column_model = {
        'pca_components': pca.components_,    # (k, B)
        'pca_mean': pca.mean_,                 # (B,)
        'scaler_mean': scaler.mean_,           # (B,)
        'scaler_scale': scaler.scale_,         # (B,)
        'n_components': k,
    }

    return col_pca, column_model


# ═══════════════════════════════════════════════════════════════
#  批量预计算（加速前端实时扫描）
# ═══════════════════════════════════════════════════════════════

def precompute_all_columns(
    data: np.ndarray,
    level: str = "light",
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    预计算所有列的压缩数据。

    data: (B, H, W)
    level: 压缩程度

    返回: (model, compressed_stack)
      model: 包含 scaler/pca/元数据
      compressed_stack: (W, H, k) 所有列的压缩数据
    """
    model = fit_pca_model(data, level)
    bands, height, width = data.shape
    k = model['n_components']

    compressed_stack = np.zeros((width, height, k), dtype=np.float64)

    for w in range(width):
        column = data[:, :, w]  # (B, H)
        compressed_stack[w] = transform_column(column, model)

    return model, compressed_stack


if __name__ == '__main__':
    # 自测
    data = np.random.rand(80, 348, 512).astype(np.float64)
    model = fit_pca_model(data, level="light")
    print(f"Bands: {model['original_bands']} → {model['n_components']}")
    print(f"Components shape: {model['pca_components'].shape}")

    col = data[:, :, 100]  # (80, 348)
    compressed = transform_column(col, model)
    print(f"Column compressed: {col.shape} → {compressed.shape}")
