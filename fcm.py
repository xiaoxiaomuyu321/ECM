import torch
import torch.nn.functional as F
from typing import Optional, Callable, Dict, Union
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

class FCM:
    def __init__(
        self,
        n_clusters: int = 5,
        m: float = 2.0,
        max_iter: int = 150,
        error: float = 1e-5,
        distance: str = "euclidean",  # 'cosine', 'minkowski'
        distance_params: Optional[Dict] = None,
        random_state: Optional[int] = 42,
        device: Optional[str] = "cpu"
    ):
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.error = error
        self.distance = distance
        self.distance_params = distance_params or {}
        self.random_state = random_state
        self.device = device

        self.trained = False

    def _init_membership(self, n_samples: int):
        torch.manual_seed(self.random_state)
        u = torch.rand((n_samples, self.n_clusters), device=self.device)
        u = u / u.sum(dim=1, keepdim=True)
        return u

    def _calculate_centers(self, X: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        um = u ** self.m
        return (um.T @ X) / um.sum(dim=0)[:, None]

    def _compute_distance(self, X: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        if self.distance == "euclidean":
            return torch.cdist(X, centers, p=2)
        elif self.distance == "minkowski":
            p = self.distance_params.get("p", 1.0)
            return torch.cdist(X, centers, p=p)
        elif self.distance == "cosine":
            return 1.0 - F.cosine_similarity(X.unsqueeze(1), centers.unsqueeze(0), dim=-1)
        else:
            raise ValueError(f"Unsupported distance: {self.distance}")

    def _update_membership(self, dist: torch.Tensor) -> torch.Tensor:
        power = 2.0 / (self.m - 1)
        temp = dist ** power
        denominator = temp.unsqueeze(2) / temp.unsqueeze(1)
        denominator = denominator.sum(dim=2)
        return 1.0 / denominator

    def fit(self, X: Union[np.ndarray, torch.Tensor]):
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        else:
            X = X.to(self.device)

        n_samples = X.shape[0]
        u = self._init_membership(n_samples)

        for _ in range(self.max_iter):
            u_old = u.clone()
            centers = self._calculate_centers(X, u)
            dist = self._compute_distance(X, centers)
            u = self._update_membership(dist)

            if torch.norm(u - u_old) < self.error:
                break

        self.u = u
        self.centers_ = centers
        self.trained = True

    def soft_predict(self, X: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        if not self.trained:
            raise RuntimeError("Call fit() before soft_predict().")
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        else:
            X = X.to(self.device)

        dist = self._compute_distance(X, self.centers_)
        return self._update_membership(dist)

    def predict(self, X: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        return self.soft_predict(X).argmax(dim=1)

    @property
    def partition_coefficient(self) -> float:
        return (self.u ** 2).mean().item()

    @property
    def partition_entropy_coefficient(self) -> float:
        u_log_u = self.u * torch.log2(self.u + 1e-12)
        return -u_log_u.mean().item()


if __name__ == "__main__":

    # 生成模拟数据
    X, _ = make_blobs(n_samples=2000, centers=150, n_features=2, random_state=42)

    # 初始化和拟合模型
    fcm =FCM(n_clusters=150, m=2.0, random_state=42, device="cpu")
    fcm.fit(X)

    # 获取预测标签
    labels = fcm.predict(X).cpu().numpy()

    # 可视化聚类结果
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=30)
    plt.scatter(fcm.centers_[:, 0].cpu(), fcm.centers_[:, 1].cpu(), c='red', marker='x', s=200)
    plt.title("Torch-FCM Clustering Result")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)
    plt.show()