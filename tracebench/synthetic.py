"""课程合成基准的本地实现。生成类人脸与带模拟痕迹的类人脸，无外部数据。"""

import numpy as np

IMAGE_SIZE = 256


def _make_real_face(rng: np.random.RandomState) -> np.ndarray:
    """程序化生成一张 256×256 的"类人脸"真实图像（RGB uint8）。

    结构：肤色径向渐变底 + 眼睛/眉毛/鼻子/嘴 + 顶部发带 + 高斯纹理噪声。
    """
    h = w = IMAGE_SIZE
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    cx, cy = w / 2 + rng.uniform(-6, 6), h / 2 + rng.uniform(-6, 6)

    # 肤色底：径向渐变（中心更亮）
    base_hue = rng.uniform(-10, 10)
    skin = np.array([200, 170, 150], dtype=np.float32) + base_hue
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (w / 2)
    r = np.clip(r, 0, 1.2)
    img = skin[None, None, :] * (1.0 - 0.45 * r[..., None])
    img += rng.normal(0, 3, img.shape)

    # 眼睛
    for ex in (-34, 34):
        exx = cx + ex
        ey = cy - 18
        eye = (xx - exx) ** 2 + (yy - ey) ** 2
        img[eye < 10**2] = [255, 255, 255]
        img[eye < 5**2] = [40, 30, 30]
    # 眉毛
    for ex in (-34, 34):
        exx = cx + ex
        ey = cy - 32
        m = ((xx - exx) ** 2 / 18**2 + (yy - ey) ** 2 / 4**2) < 1
        img[m] = [80, 55, 40]
    # 鼻子
    m = (np.abs(xx - cx) < 5) & (np.abs(yy - cy - 6) < 18)
    img[m] *= 0.92
    # 嘴
    my = cy + 34
    m = ((xx - cx) ** 2 / 26**2 + (yy - my) ** 2 / 6**2) < 1
    img[m] = [150, 70, 70]
    # 顶部发带
    m = yy < 40
    img[m] = [60 + rng.uniform(-10, 10), 40, 35]

    return np.clip(img, 0, 255).astype(np.uint8)


def _add_fake_trace(real: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """在真实图上注入"合成融合边界"伪造痕迹，生成 DeepFake 模拟图。

    痕迹组成（对应真实 DeepFake 的换脸融合痕迹）：
    1. 人脸内部（椭圆区域）颜色偏移（每通道独立随机偏移）
    2. 边界带内的高频振铃（模拟融合边界/重采样振铃伪影）
    3. 内部轻度高频噪声（模拟生成网络的上采样伪影）。
    """
    img = real.astype(np.float32).copy()
    h, w, _ = img.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    cx, cy = w / 2 + rng.uniform(-3, 3), h / 2 + rng.uniform(-3, 3)
    rx, ry = w * 0.32, h * 0.40
    oval = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    inside = oval < 1.0
    # 颜色偏移（模拟换脸区域色差）
    band = (oval > 0.85) & (oval < 1.15)
    shift = rng.uniform([-6, -4, -2], [6, 4, 2])
    img[inside] += shift
    # 边界高频振铃
    ring = 6.0 * np.sin(np.pi * oval * 8) * band
    img[..., 0] += ring
    img[..., 1] += ring * 0.8
    img[..., 2] += ring * 0.6
    # 内部高频噪声
    img[inside] += rng.normal(0, 1.5, img[inside].shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_split(real: int, fake: int, seed: int):
    """按原协议先生成全部真类，再生成假类。不同划分各自初始化随机序列。"""
    if min(real, fake) < 1:
        raise ValueError("两类至少各需要一张图像")
    rng = np.random.RandomState(seed)
    images = np.empty((real + fake, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    labels = np.zeros(real + fake, dtype=np.int64)
    labels[real:] = 1
    for index, label in enumerate(labels):
        base = _make_real_face(rng)
        images[index] = _add_fake_trace(base, rng) if label else base
    return images, labels
