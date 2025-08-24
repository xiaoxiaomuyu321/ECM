import torch
import math
from ecm import ECM


class TECM:
    """
    Transfer Evidential C-Means (TECM) 聚类算法 - PyTorch实现

    参数:
        Cs (int): 源域聚类数量
        Ct (int): 目标域聚类数量
        lambda_ (float): 迁移学习权重(默认0.5)
        version (int): 焦元选择版本，0: 所有2^K焦元; 1: 大小≤2的焦元(除全集外)
        alpha (float): 焦元基数指数(默认1)
        beta (float): 质量指数(默认2)
        delta (float): 到空集的距离(默认10)
        max_iter (int): 最大迭代次数(默认100)
        tol (float): 收敛阈值(默认1e-3)
    """

    def __init__(self, Cs, Ct, lambda_=0.5, version=0, alpha=1, beta=2, delta=10, max_iter=100, tol=1e-3):
        self.Cs = Cs
        self.Ct = Ct
        self.lambda_ = lambda_
        self.version = version
        self.alpha = alpha
        self.beta = beta
        self.delta = delta
        self.max_iter = max_iter
        self.tol = tol

        # 结果存储
        self.m = None
        self.g = None
        self.gplus = None
        self.pl = None
        self.BetP = None
        self.J_history = None

    def fit(self, Xs, Xt):
        """
        执行TECM聚类

        参数:
            Xs (torch.Tensor): 源域数据矩阵，形状为(ns, d)，ns为样本数，d为特征维度
            Xt (torch.Tensor): 目标域数据矩阵，形状为(nt, d)，nt为样本数，d为特征维度

        返回:
            self: 返回TECM实例
        """
        # 验证输入
        if Xs.shape[1] != Xt.shape[1]:
            raise ValueError("源域和目标域数据必须具有相同的特征维度")

        device = Xt.device

        # 打印参数信息
        print('-------------------------------------------')
        print('Transfer Evidential C-Means - PyTorch Implementation')
        print('-------------------------------------------')
        print(f'Source samples = {Xs.shape[0]}')
        print(f'Target samples = {Xt.shape[0]}')
        print(f'Feature dimension = {Xt.shape[1]}')
        print(f'Source clusters = {self.Cs}')
        print(f'Target clusters = {self.Ct}')
        print(f'Transfer weight (lambda) = {self.lambda_:.2f}')
        print(f'alpha = {self.alpha:.2f}')
        print(f'beta = {self.beta:.2f}')
        print(f'delta = {self.delta:.2f}')
        print(f'version = {self.version}')

        delta2 = self.delta ** 2
        nt, d = Xt.shape

        # 1. 训练源域ECM模型
        print("\nTraining source domain ECM model...")
        ecm_source = ECM(K=self.Cs, version=self.version, alpha=self.alpha,
                         beta=self.beta, delta=self.delta, init=0)
        source_results = ecm_source.fit(Xs)
        gs = source_results.g  # 源域聚类中心
        Fs = source_results.F  # 源域焦元矩阵

        # 计算源域焦元中心Vs_plus
        Vs_plus = self._compute_focal_centers(gs, Fs)

        print("\nTraining target domain TECM model...")

        # ================== 构建目标域焦元矩阵F ==================
        nbFoc = 2 ** self.Ct  # 焦元总数(包括空集)
        # 生成所有可能的焦元(二进制表示)
        indices = torch.arange(nbFoc, device=device)
        k_range = torch.arange(self.Ct, device=device)
        F = ((indices.view(-1, 1) & (1 << k_range)) > 0).float()

        # 计算焦元基数(排除空集)
        c = F[1:].sum(dim=1)  # 焦元基数(各焦元包含的聚类数)

        # ================== 初始化目标域聚类中心 ==================
        print('Random initialization of target centers')
        g = torch.randn(self.Ct, d, device=device)

        # ================== 迭代优化 ==================
        print('-----------------------------------------')
        print('Optimization')

        self.J_history = []
        m = torch.zeros((nt, nbFoc - 1), device=device)  # 质量分配(排除空集)

        for iter in range(self.max_iter):
            # 1. 计算每个焦元(非空)的聚类中心gplus
            gplus = self._compute_focal_centers(g, F)

            # 2. 计算样本到各焦元中心的距离
            diff = Xt.unsqueeze(1) - gplus.unsqueeze(0)
            D = torch.sum(diff ** 2, dim=2)  # (nt, nbFoc-1)

            # 3. 更新质量分配
            for i in range(nt):
                dist_i = D[i]  # 当前样本到各焦元的距离
                for j in range(nbFoc - 1):
                    # 计算vect3: (D_ij / D_ik)^{1/(beta-1)} * (c_j^{alpha/(beta-1)} / c_k^{alpha/(beta-1)}
                    ratio = (dist_i[j] / dist_i) ** (1 / (self.beta - 1))
                    weight = (c[j] ** (self.alpha / (self.beta - 1))) / (c ** (self.alpha / (self.beta - 1)))
                    vect3 = ratio * weight

                    # 计算分母: sum(vect3) + (c_j^alpha * D_ij / delta2)^{1/(beta-1)}
                    denom = vect3.sum() + (c[j] ** self.alpha * dist_i[j] / delta2) ** (1 / (self.beta - 1))

                    # 更新质量m[i, j]
                    m[i, j] = 1 / denom

            # 4. 计算迁移关系矩阵R
            # 计算目标焦元中心与源焦元中心的距离
            dist_focal = self.disfcm(gplus, Vs_plus)  # (nbFoc-1, nbFoc_source-1)

            # 计算迁移矩阵R
            temp = c.unsqueeze(1) ** (-self.alpha / (self.beta - 1)) * dist_focal ** (-2 / (self.beta - 1))
            R = temp / temp.sum(dim=1, keepdim=True)  # (nbFoc-1, nbFoc_source-1)
            R_1 = R.T  # (nbFoc_source-1, nbFoc-1)

            # 5. 更新聚类中心g
            # 构建线性方程组 A * g = B
            A1 = torch.zeros(self.Ct, self.Ct, device=device)
            A2 = torch.zeros(self.Ct, self.Ct, device=device)
            B1 = torch.zeros(self.Ct, d, device=device)
            B2 = torch.zeros(self.Ct, d, device=device)

            for k in range(self.Ct):
                for l in range(self.Ct):
                    # 找到包含聚类k和l的所有焦元(非空)
                    contains_k_l = (F[1:, k] == 1) & (F[1:, l] == 1)
                    indices = contains_k_l.nonzero(as_tuple=True)[0]

                    # 更新A1矩阵 (目标域部分)
                    if len(indices) > 0:
                        mj = m[:, indices] ** self.beta
                        c_vals = c[indices] ** (self.alpha - 2)
                        A1[l, k] = torch.sum(mj) * torch.sum(c_vals)

                    # 更新A2矩阵 (迁移部分)
                    if len(indices) > 0:
                        Rj = R_1[:, indices] ** self.beta
                        c_vals = c[indices] ** (self.alpha - 2)
                        A2[l, k] = torch.sum(Rj) * torch.sum(c_vals)

            for l in range(self.Ct):
                # 找到包含聚类l的所有焦元(非空) - 目标域部分
                contains_l = (F[1:, l] == 1)
                indices = contains_l.nonzero(as_tuple=True)[0]

                if len(indices) > 0:
                    # 计算B1矩阵
                    mi = (c[indices] ** (self.alpha - 1)).unsqueeze(0) * (m[:, indices] ** self.beta)
                    s = mi.sum(dim=1, keepdim=True)  # (n, 1)
                    x_weighted = Xt * s  # (n, d)
                    B1[l] = x_weighted.sum(dim=0)  # (d,)

                # 计算B2矩阵 - 迁移部分
                if len(indices) > 0:
                    Ri = (c[indices] ** (self.alpha - 1)).unsqueeze(0) * (R_1[:, indices] ** self.beta)
                    s = Ri.sum(dim=1, keepdim=True)  # (nbFoc_source-1, 1)
                    v_weighted = Vs_plus * s  # (nbFoc_source-1, d)
                    B2[l] = v_weighted.sum(dim=0)  # (d,)

            # 求解线性方程组 (A1 + lambda*A2) * g = (B1 + lambda*B2)
            try:
                A = A1 + self.lambda_ * A2
                B = B1 + self.lambda_ * B2
                g = torch.linalg.solve(A, B)
            except:
                # 如果A奇异，使用伪逆
                g = torch.linalg.pinv(A) @ B

            # 6. 计算目标函数
            mvide = 1 - m.sum(dim=1)  # 空集质量
            J1 = (m ** self.beta * D * (c ** self.alpha).unsqueeze(0)).sum()
            J2 = delta2 * (mvide ** self.beta).sum()

            # 迁移正则项
            R_term = (R_1 ** self.beta * dist_focal.T ** 2 * (c ** self.alpha).unsqueeze(0)).sum()
            J3 = self.lambda_ * R_term

            J = J1 + J2 + J3
            self.J_history.append(J.item())

            print(f'Iteration {iter + 1}: Objective function = {J.item():.3f}')

            # 检查收敛条件
            if iter > 0 and abs(self.J_history[-1] - self.J_history[-2]) < self.tol:
                print(f'Converged at iteration {iter + 1}')
                break

        # ================== 后处理 ==================
        # 添加空集质量(第一列)
        self.m = torch.cat([mvide.unsqueeze(1), m], dim=1)  # (nt, nbFoc)

        # 计算plausibility和BetP
        self.pl = torch.zeros(nt, self.Ct, device=device)
        self.BetP = torch.zeros(nt, self.Ct, device=device)

        # 如果使用version=1，则选择大小≤2的焦元
        if self.version == 1 and self.Ct > 3:
            # 选择基数≤2的焦元(除全集外)
            card_F = F.sum(dim=1)  # 每个焦元的基数
            small_foc = (card_F <= 2) & (torch.arange(nbFoc, device=device) != nbFoc - 1)
            indices = torch.cat([small_foc.nonzero(as_tuple=True)[0],
                                 torch.tensor([nbFoc - 1], device=device)])
            self.m = self.m[:, indices]
            F = F[indices]

        for i in range(nt):
            self.pl[i] = self.mtopl(self.m[i])[1:1 + self.Ct]  # 只取单聚类焦元的似然
            self.BetP[i] = self.betp(self.m[i])

        # 保存最终结果
        self.g = g
        self.gplus = gplus

        print('End of optimization')
        print('-------------------------------------------')

        return self

    def _compute_focal_centers(self, g, F):
        """计算焦元中心"""
        nbFoc = F.shape[0]
        d = g.shape[1]
        gplus = []

        for i in range(1, nbFoc):  # 排除空集(索引0)
            fi = F[i]  # 当前焦元
            mask = fi.bool()
            # 计算焦元对应的聚类中心(加权平均)
            if fi.sum() > 0:
                center = g[mask].mean(dim=0)
            else:
                center = g.mean(dim=0)  # 空集处理
            gplus.append(center)
        return torch.stack(gplus)  # (nbFoc-1, d)

    @staticmethod
    def disfcm(v_source: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        """计算样本点到聚类中心的欧氏距离"""
        diff = v_source.unsqueeze(1) - center.unsqueeze(0)
        distances = torch.sqrt(torch.sum(diff ** 2, dim=2))
        return distances

    @staticmethod
    def mtob(m_vector: torch.Tensor) -> torch.Tensor:
        """通过快速莫比乌斯变换(FMT)将质量函数m转换为信度函数b"""
        lm = m_vector.numel()
        natoms = round(math.log2(lm))

        # 验证输入长度是否为2的幂
        if 2 ** natoms != lm:
            raise ValueError("输入向量长度必须是2的幂")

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
        """从信度函数计算似然函数"""
        lm = belief_vector.numel()
        natoms = round(math.log2(lm))

        # 验证输入长度是否为2的幂
        if 2 ** natoms != lm:
            raise ValueError("输入向量长度必须是2的幂")

        # 计算似然函数：pl(A) = 全集 - b(全集\A)
        full_set_belief = belief_vector[-1]
        pl_vector = full_set_belief - torch.flip(belief_vector, [0])

        # 确保空集似然值为0
        pl_vector[0] = 0.0

        return pl_vector

    @classmethod
    def mtopl(cls, m_vector: torch.Tensor) -> torch.Tensor:
        """通过FMT将质量函数m转换为似然函数pl"""
        b_vector = cls.mtob(m_vector)
        return cls.btopl(b_vector)

    @staticmethod
    def betp(m_vector: torch.Tensor) -> torch.Tensor:
        """计算质量函数的Pignistic概率"""
        lm = m_vector.numel()
        natoms = round(math.log2(lm))

        # 验证输入长度是否为2的幂
        if 2 ** natoms != lm:
            raise ValueError("输入向量长度必须是2的幂")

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


# 测试TECM算法
if __name__ == "__main__":
    # 生成示例数据
    torch.manual_seed(42)

    # 源域数据 (3个高斯分布的簇)
    ns = 300
    n_features = 2
    n_clusters_s = 3
    cluster1 = torch.randn(ns // 3, n_features) + torch.tensor([0, 5])
    cluster2 = torch.randn(ns // 3, n_features) + torch.tensor([5, 0])
    cluster3 = torch.randn(ns // 3, n_features) + torch.tensor([5, 5])
    Xs = torch.cat([cluster1, cluster2, cluster3], dim=0)

    # 目标域数据 (相似的簇结构但有偏移)
    nt = 200
    cluster1_t = torch.randn(nt // 2, n_features) + torch.tensor([0, 4.8])
    cluster2_t = torch.randn(nt // 2, n_features) + torch.tensor([4.9, -0.1])
    Xt = torch.cat([cluster1_t, cluster2_t], dim=0)

    print("源域数据形状:", Xs.shape)
    print("目标域数据形状:", Xt.shape)

    # 创建并训练TECM模型
    tecm = TECM(
        Cs=n_clusters_s,
        Ct=2,  # 目标域聚类数
        lambda_=0.7,  # 迁移学习权重
        version=0,
        alpha=1,
        beta=2,
        delta=10,
        max_iter=100,
        tol=1e-3
    )
    tecm.fit(Xs, Xt)

    # 输出结果
    print("\n目标域聚类中心:")
    print(tecm.g)

    print("\n目标函数历史:", tecm.J_history)

    print("\nPignistic概率 (前5个样本):")
    print(tecm.BetP[:5])