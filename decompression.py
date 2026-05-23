"""
智慧农业 — 云端解压模块（列级 PCA 逆变换）
使用端侧预拟合的 PCA 模型，逐列重构。
"""

import numpy as np
from typing import Dict, Any


# ═══════════════════════════════════════════════════════════════
#  逐列解压重构
# ═══════════════════════════════════════════════════════════════

def inverse_transform_column(
    compressed: np.ndarray,    # (H, k) 压缩后的单列数据
    model: Dict[str, Any],
) -> np.ndarray:
    """
    使用预拟合的 PCA 模型解压单列数据。

    compressed: (H, k)  压缩后的列
    model: fit_pca_model 返回的模型，须包含:
      - scaler: StandardScaler
      - pca: PCA
      - pca_components (备选)
      - pca_mean (备选)
      - scaler_mean (备选)
      - scaler_scale (备选)

    返回: (B, H) 重构后的原始波段列数据
    """
    scaler = model.get('scaler')
    pca = model.get('pca')

    # PCA 逆变换: (H, k) → (H, B)
    if pca is not None:
        reconstructed_std = pca.inverse_transform(compressed)
    else:
        # 无 PCA 对象时用矩阵手动计算
        comp = model['pca_components']
        mean = np.atleast_1d(model['pca_mean'].squeeze())
        reconstructed_std = compressed @ comp + mean[None, :]

    # 逆标准化: (H, B) → (H, B)
    if scaler is not None:
        reconstructed = scaler.inverse_transform(reconstructed_std)
    else:
        s_mean = np.atleast_1d(model['scaler_mean'].squeeze())
        s_scale = np.atleast_1d(model['scaler_scale'].squeeze())
        reconstructed = reconstructed_std * s_scale[None, :] + s_mean[None, :]

    return reconstructed.T  # (B, H)


# ═══════════════════════════════════════════════════════════════
#  逐列独立解压（不借助全图模型，仅用该列自己的参数）
# ═══════════════════════════════════════════════════════════════

def inverse_from_column_params(
    compressed: np.ndarray,       # (H, k) 压缩后的单列数据
    column_model: Dict[str, Any], # fit_and_compress_column 返回的 model
) -> np.ndarray:
    """
    使用该列自己的 PCA 参数解压，完全不依赖其他列或全图。

    compressed: (H, k)
    column_model: dict of arrays
        pca_components: (k, B)
        pca_mean: (B,)
        scaler_mean: (B,)
        scaler_scale: (B,)

    返回: (B, H) 重构后的列数据
    """
    pca_comp = np.atleast_2d(column_model['pca_components'])
    pca_m = np.atleast_1d(column_model['pca_mean'].squeeze())
    s_m = np.atleast_1d(column_model['scaler_mean'].squeeze())
    s_s = np.atleast_1d(column_model['scaler_scale'].squeeze())

    # PCA 逆: (H, k) @ (k, B) + (B,) → (H, B)
    reconstructed_std = compressed @ pca_comp + pca_m[None, :]

    # 逆标准化: (H, B) * (B,) + (B,) → (H, B)
    reconstructed = reconstructed_std * s_s[None, :] + s_m[None, :]

    return reconstructed.T  # (B, H)


# ═══════════════════════════════════════════════════════════════
#  批量逆变换
# ═══════════════════════════════════════════════════════════════

def reconstruct_all_columns(
    compressed_stack: np.ndarray,   # (W, H, k)
    model: Dict[str, Any],
) -> np.ndarray:
    """
    重构所有列，组装回完整图像。

    返回: (B, H, W)
    """
    W, H, k = compressed_stack.shape
    B = model['original_bands']

    reconstructed = np.zeros((B, H, W), dtype=np.float64)
    for w in range(W):
        reconstructed[:, :, w] = inverse_transform_column(compressed_stack[w], model)

    return reconstructed


if __name__ == '__main__':
    from compression import fit_pca_model, transform_column, precompute_all_columns

    data = np.random.rand(80, 348, 512).astype(np.float64)
    model, comp_stack = precompute_all_columns(data, level="light")
    print(f"Compressed stack shape: {comp_stack.shape}")

    # 测试单列
    col = data[:, :, 100]
    comp = transform_column(col, model)
    recon = inverse_transform_column(comp, model)
    print(f"Column: {col.shape} → compressed: {comp.shape} → reconstructed: {recon.shape}")
    mse = float(np.mean((col - recon)**2))
    print(f"Column MSE: {mse:.6f}")

    # 测试全图
    recon_all = reconstruct_all_columns(comp_stack, model)
    mse_all = float(np.mean((data - recon_all)**2))
    print(f"Full image MSE: {mse_all:.6f}")
