"""D5 和 D6 的加权训练与数值推理。"""

from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import extract_robust_features


class Detector:
    """多尺度特征上的线性分类器与 RBF 核分类器。"""

    def __init__(self, name):
        if name not in ("D5", "D6"):
            raise ValueError("需要 D5 或 D6")
        self.name = name

    def fit(self, features, targets, weights):
        if features.shape != (len(targets), 780) or set(targets) != {0, 1}:
            raise ValueError("需要与两类标签对应的 780 维特征")
        if weights.shape != targets.shape or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("样本权重必须为有限正数")
        scaler = StandardScaler().fit(features)
        self.mean, self.scale = scaler.mean_, scaler.scale_
        scaled = scaler.transform(features)

        def fit_linear(x):
            return LogisticRegression(C=0.05, max_iter=1500, random_state=42).fit(
                x, targets, sample_weight=weights
            )

        linear = fit_linear(scaled)
        if self.name == "D6":
            # 仅用训练集初始线性权重排序。保留原 780 维表示，降低其余维度的影响。
            ranking = np.argsort(np.abs(linear.coef_[0]))[::-1]
            self.scale[ranking[64:]] *= 1e6
            scaled = (features - self.mean) / self.scale
            linear = fit_linear(scaled)
        kernel = SVC(C=2.0, gamma="scale", random_state=42).fit(
            scaled, targets, sample_weight=weights
        )
        self.linear_coef = linear.coef_[0]
        self.linear_intercept = float(linear.intercept_[0])
        self.support_vectors = kernel.support_vectors_
        self.dual_coef = kernel.dual_coef_[0]
        self.kernel_intercept = float(kernel.intercept_[0])
        self.gamma = float(kernel._gamma)
        return self

    def predict_features(self, features):
        z = (features - self.mean) / self.scale
        probability = expit(z @ self.linear_coef + self.linear_intercept)
        distances = np.maximum(
            np.sum(z**2, axis=1)[:, None]
            + np.sum(self.support_vectors**2, axis=1)[None, :]
            - 2 * z @ self.support_vectors.T,
            0.0,
        )
        margin = np.exp(-self.gamma * distances) @ self.dual_coef + self.kernel_intercept
        return 0.25 * probability + 0.75 * expit(3.0 * margin)

    def predict(self, image):
        return float(self.predict_features(extract_robust_features(image)[None])[0])

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"{self.name}.npz", **vars(self))

    @classmethod
    def load(cls, folder, name):
        model = cls(name)
        with np.load(Path(folder) / f"{name}.npz", allow_pickle=False) as data:
            if str(data["name"]) != name:
                raise ValueError("模型名称与文件不匹配")
            for key in (
                "mean",
                "scale",
                "linear_coef",
                "support_vectors",
                "dual_coef",
                "linear_intercept",
                "kernel_intercept",
                "gamma",
            ):
                value = data[key]
                if not np.isfinite(value).all():
                    raise ValueError("模型含有非有限参数")
                setattr(model, key, float(value) if value.ndim == 0 else value)
        if (
            model.mean.shape != (780,)
            or model.scale.shape != (780,)
            or model.linear_coef.shape != (780,)
            or np.any(model.scale <= 0)
            or model.support_vectors.shape != (len(model.dual_coef), 780)
            or model.gamma <= 0
        ):
            raise ValueError("权重维度或缩放参数无效")
        return model
