import torch
import math
import numpy as np
from sklearn.cluster import KMeans


class ECM:
    """
    Evidential C-Means (ECM) 聚类算法 - PyTorch实现

    参数:
        K (int): 期望的聚类数量
        version (int): 焦元选择版本，0: 所有2^K焦元; 1: 大小≤2的焦元(除全集外)
        alpha (float): 焦元基数指数(默认1)
        beta (float): 质量指数(默认2)
        delta (float): 到空集的距离(默认10)
        init (int): 初始化方法，0: 随机初始化; 1: 使用FCM初始化
        max_iter (int): 最大迭代次数(默认100)
        tol (float): 收敛阈值(默认1e-3)
    """

    def __init__(self, K, version=0, alpha=1, beta=2, delta=10, init=0, max_iter=100, tol=1e-3):
        self.K = K
        self.version = version
        self.alpha = alpha
        self.beta = beta
        self.delta = delta
        self.init = init
        self.max_iter = max_iter
        self.tol = tol

        # 结果存储
        self.m = None
        self.g = None
        self.F = None
        self.pl = None
        self.BetP = None
        self.J_history = None
        self.N = None

    def fit(self, x):
        """
        执行ECM聚类

        参数:
            x (torch.Tensor): 输入数据矩阵，形状为(n, d)，n为样本数，d为特征维度

        返回:
            self: 返回ECM实例
        """
        n, d = x.shape
        device = x.device
        delta2 = self.delta ** 2

        # 打印参数信息
        print('-------------------------------------------')
        print('Evidential c-means - PyTorch Implementation')
        print('-------------------------------------------')
        print(f'Number of objects = {n}')
        print(f'Number of clusters = {self.K}')
        print(f'Feature dimension = {d}')
        print(f'alpha = {self.alpha:.2f}')
        print(f'beta = {self.beta:.2f}')
        print(f'delta = {self.delta:.2f}')
        print(f'version = {self.version}')
        print(f'init method = {"FCM" if self.init == 1 else "Random"}')

        # ================== 构建焦元矩阵F ==================
        nbFoc = 2 ** self.K  # 焦元总数(包括空集)
        indices = torch.arange(nbFoc, device=device)
        k_range = torch.arange(self.K, device=device)
        self.F = ((indices.view(-1, 1) & (1 << k_range)) > 0).float()

        # 计算焦元基数(排除空集)
        c = self.F[1:].sum(dim=1)

        # ================== 初始化聚类中心 ==================
        if self.init == 0:
            print('Random initialization of the centers')
            self.g = torch.randn(self.K, d, device=device)
        else:
            print('Initialization of the centers using FCM/K-means')
            kmeans = KMeans(n_clusters=self.K, n_init=10).fit(x.cpu().numpy())
            self.g = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)

        # ================== 迭代优化 ==================
        print('-----------------------------------------')
        print('Optimization')

        self.J_history = []
        m = torch.zeros((n, nbFoc - 1), device=device)  # 质量分配(排除空集)

        for iter in range(self.max_iter):
            # 1. 计算焦元中心
            gplus = self._compute_focal_centers()

            # 2. 计算样本到焦元中心的距离
            diff = x.unsqueeze(1) - gplus.unsqueeze(0)
            D = torch.sum(diff ** 2, dim=2)  # (n, nbFoc-1)

            # 3. 更新质量分配
            m = self._update_membership(m, D, c, delta2)

            # 4. 更新聚类中心
            self._update_centers(m, c, x)

            # 5. 计算目标函数
            mvide = 1 - m.sum(dim=1)  # 空集质量
            J1 = (m ** self.beta * D * (c ** self.alpha).unsqueeze(0)).sum()
            J2 = delta2 * (mvide ** self.beta).sum()
            J = J1 + J2
            self.J_history.append(J.item())

            print(f'Iteration {iter + 1}: Objective function = {J.item():.3f}')

            # 检查收敛条件
            if iter > 0 and abs(self.J_history[-1] - self.J_history[-2]) < self.tol:
                print(f'Converged at iteration {iter + 1}')
                break

        # ================== 后处理 ==================
        # 添加空集质量(第一列)
        self.m = torch.cat([mvide.unsqueeze(1), m], dim=1)  # (n, nbFoc)

        # 计算plausibility和BetP
        self.pl = torch.zeros(n, self.K, device=device)
        self.BetP = torch.zeros(n, self.K, device=device)

        for i in range(n):
            self.pl[i] = self.mtopl(self.m[i])[1:1 + self.K]  # 只取单聚类焦元的似然
            self.BetP[i] = self.betp(self.m[i])

        # 计算非特异性指标N
        card_F = self.F.sum(dim=1)  # 每个焦元的基数
        card_F[0] = self.K  # 空集的基数设为K
        self.N = (self.m * torch.log(card_F)).sum() / (n * math.log(self.K))

        # 如果使用version=1，则选择大小≤2的焦元
        if self.version == 1 and self.K > 3:
            self._apply_version_constraint(nbFoc, card_F)

        print('End of optimization')
        print('-------------------------------------------')

        return self

    def _compute_focal_centers(self):
        """计算焦元中心"""
        gplus = []
        for i in range(1, self.F.shape[0]):  # 排除空集(索引0)
            fi = self.F[i]  # 当前焦元
            mask = fi.bool()
            # 计算焦元对应的聚类中心(加权平均)
            if fi.sum() > 0:
                center = self.g[mask].mean(dim=0)
            else:
                center = self.g.mean(dim=0)  # 空集处理
            gplus.append(center)
        return torch.stack(gplus)  # (nbFoc-1, d)

    def _update_membership(self, m, D, c, delta2):
        """更新质量分配矩阵"""
        for i in range(D.shape[0]):
            dist_i = D[i]  # 当前样本到各焦元的距离
            for j in range(D.shape[1]):
                # 计算vect3: (D_ij / D_ik)^{1/(beta-1)} * (c_j^{alpha/(beta-1)} / c_k^{alpha/(beta-1)}
                ratio = (dist_i[j] / dist_i) ** (1 / (self.beta - 1))
                weight = (c[j] ** (self.alpha / (self.beta - 1))) / (c ** (self.alpha / (self.beta - 1)))
                vect3 = ratio * weight

                # 计算分母: sum(vect3) + (c_j^alpha * D_ij / delta2)^{1/(beta-1)}
                denom = vect3.sum() + (c[j] ** self.alpha * dist_i[j] / delta2) ** (1 / (self.beta - 1))

                # 更新质量m[i, j]
                m[i, j] = 1 / denom
        return m

    def _update_centers(self, m, c, x):
        """更新聚类中心"""
        A = torch.zeros(self.K, self.K, device=x.device)
        B = torch.zeros(self.K, x.shape[1], device=x.device)

        # 构建线性方程组 A * g = B
        for k in range(self.K):
            for l in range(self.K):
                # 找到包含聚类k和l的所有焦元(非空)
                contains_k_l = (self.F[1:, k] == 1) & (self.F[1:, l] == 1)
                indices = contains_k_l.nonzero(as_tuple=True)[0]

                # 更新A矩阵
                if len(indices) > 0:
                    mj = m[:, indices] ** self.beta
                    c_vals = c[indices] ** (self.alpha - 2)
                    A[l, k] = torch.sum(mj) * torch.sum(c_vals)

        for l in range(self.K):
            # 找到包含聚类l的所有焦元(非空)
            contains_l = (self.F[1:, l] == 1)
            indices = contains_l.nonzero(as_tuple=True)[0]

            if len(indices) > 0:
                # 计算B矩阵
                mi = (c[indices] ** (self.alpha - 1)).unsqueeze(0) * (m[:, indices] ** self.beta)
                s = mi.sum(dim=1, keepdim=True)  # (n, 1)
                x_weighted = x * s  # (n, d)
                B[l] = x_weighted.sum(dim=0)  # (d,)

        # 求解线性方程组 A * g = B
        try:
            self.g = torch.linalg.solve(A, B)
        except:
            # 如果A奇异，使用伪逆
            self.g = torch.linalg.pinv(A) @ B

    def _apply_version_constraint(self, nbFoc, card_F):
        """应用版本约束(选择大小≤2的焦元)"""
        small_foc = (card_F <= 2) & (torch.arange(nbFoc, device=self.F.device) != nbFoc - 1)
        indices = torch.cat([small_foc.nonzero(as_tuple=True)[0],
                             torch.tensor([nbFoc - 1], device=self.F.device)])
        self.m = self.m[:, indices]
        self.F = self.F[indices]

    @staticmethod
    def mtob(m_vector: torch.Tensor) -> torch.Tensor:
        """
        通过快速莫比乌斯变换(FMT)将质量函数m转换为信度函数b

        参数:
            m_vector (torch.Tensor): 质量函数向量，长度为2^n (n为原子命题数)

        返回:
            torch.Tensor: 信度函数b向量，形状与输入相同
        """
        lm = m_vector.numel()
        natoms = round(math.log2(lm))

        # 验证输入长度是否为2的幂
        if 2 ** natoms != lm:
            raise ValueError("输入向量长度必须是2的幂 (应为 2^n，n为原子命题数)")

        b_vector = m_vector.clone().reshape(1, -1)

        # 快速莫比乌斯变换(FMT)
        for step in range(1, natoms + 1):
            i124 = 2 ** (step - 1)  # 当前步的分组数
            i842 = 2 ** (natoms - step + 1)  # 每组包含的元素数
            i421 = 2 ** (natoms - step)  # 每组中需要相加的配对数

            b_matrix = b_vector.reshape(i124, i842)

            for j in range(i421):
                odd_col = 2 * j
                even_col = 2 * j + 1
                b_matrix[:, even_col] += b_matrix[:, odd_col]

            b_vector = b_matrix.reshape(1, -1)

        return b_vector.squeeze()

    @staticmethod
    def btopl(belief_vector: torch.Tensor) -> torch.Tensor:
        """
        从信度函数 (belief) 计算似然函数 (plausibility)
        参数:
            belief_vector (torch.Tensor): 信度函数向量，长度为 2^n (n为原子命题数)
        返回:
            torch.Tensor: 似然函数向量，形状与输入相同
        """
        lm = belief_vector.numel()
        natoms = round(math.log2(lm))

        # 验证输入长度是否为2的幂
        if 2 ** natoms != lm:
            raise ValueError("输入向量长度必须是2的幂 (应为 2^n，n为原子命题数)")

        # 计算似然函数：pl(A) = 全集 - b(全集\A)
        full_set_belief = belief_vector[-1]
        pl_vector = full_set_belief - torch.flip(belief_vector, [0])

        # 确保空集似然值为0
        pl_vector[0] = 0.0

        return pl_vector

    @classmethod
    def mtopl(cls, m_vector: torch.Tensor) -> torch.Tensor:
        """
        通过FMT将质量函数m转换为似然函数pl

        参数:
            m_vector (torch.Tensor): 质量函数向量，长度为2^n (n为原子命题数)

        返回:
            torch.Tensor: 似然函数pl向量，形状与输入相同
        """
        b_vector = cls.mtob(m_vector)
        return cls.btopl(b_vector)

    @staticmethod
    def betp(m_vector: torch.Tensor) -> torch.Tensor:
        """
        计算质量函数向量 m_vector 的 Pignistic 概率转换 (BetP)
        参数:
            m_vector (torch.Tensor): 质量函数向量，长度为 2^n (n为原子命题数)
        返回:
            torch.Tensor: BetP 向量，形状为 (n,)
        """
        lm = m_vector.numel()
        natoms = round(math.log2(lm))

        # 验证输入长度是否为2的幂
        if 2 ** natoms != lm:
            raise ValueError("输入向量长度必须是2的幂 (应为 2^n，n为原子命题数)")

        # 处理空集质量为1的特殊情况
        if m_vector[0] == 1:
            return torch.ones(natoms, device=m_vector.device) / natoms

        # 生成所有子集的二进制表示矩阵 (natoms x 2^n)
        indices = torch.arange(lm, device=m_vector.device)
        k = torch.arange(natoms, device=m_vector.device)
        bit_matrix = ((indices.view(-1, 1) & (1 << k)) > 0).float().t()

        # 计算每个子集的大小 (排除空集)
        subset_sizes = bit_matrix[:, 1:].sum(dim=0)

        # 计算 BetP (排除空集)
        mass_non_empty = m_vector[1:]
        weighted_mass = mass_non_empty / subset_sizes
        betp_vector = torch.mm(bit_matrix[:, 1:], weighted_mass.view(-1, 1)).squeeze()

        # 归一化 (除以非空集总质量)
        return betp_vector / (1 - m_vector[0])


# 测试ECM类
if __name__ == "__main__":
    # 生成示例数据
    torch.manual_seed(42)
    n_samples = 300
    n_features = 2
    n_clusters = 3

    # 创建三个高斯分布的簇
    cluster1 = torch.randn(n_samples // 3, n_features) + torch.tensor([0, 5])
    cluster2 = torch.randn(n_samples // 3, n_features) + torch.tensor([5, 0])
    cluster3 = torch.randn(n_samples // 3, n_features) + torch.tensor([5, 5])

    X = torch.cat([cluster1, cluster2, cluster3], dim=0)

    print("数据形状:", X.shape)

    # 创建并训练ECM模型
    ecm = ECM(
        K=n_clusters,
        version=0,
        alpha=1,
        beta=2,
        delta=10,
        init=1,
        max_iter=100,
        tol=1e-3
    )
    results = ecm.fit(X)

    # 输出结果
    print("\n聚类中心:")
    print(ecm.g)

    print("\n目标函数历史:", ecm.J_history)

    print("\nPignistic概率 (前5个样本):")
    print(ecm.BetP[:5])

    print("\n非特异性指标 N:", ecm.N)