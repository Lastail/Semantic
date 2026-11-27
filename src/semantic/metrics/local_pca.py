import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

def compute_local_pca_dimension(vecs, k_neighbors=20, var_threshold=0.99):
    """计算一组向量的局部 PCA 内在维度。"""
    N = vecs.shape[0]
    # 如果输入维度太高（比如 5120），先全局降维防止内存爆炸
    if vecs.shape[1] > 128:
        global_pca = PCA(n_components=128, random_state=42)
        vecs = global_pca.fit_transform(vecs)

    if N < k_neighbors + 1:
        raise ValueError(f"样本数 {N} 不足以构建 {k_neighbors} 个邻居")

    # KNN 寻找邻居
    nn = NearestNeighbors(n_neighbors=k_neighbors + 1, metric='euclidean')
    nn.fit(vecs)
    distances, indices = nn.kneighbors(vecs)

    local_dims = np.zeros(N, dtype=int)

    for i in range(N):
        # 提取邻域点 (包含自身)
        neighborhood = vecs[indices[i]] 
        # 局部中心化
        local_mean = np.mean(neighborhood, axis=0)
        centered = neighborhood - local_mean
        
        # 局部 PCA
        pca = PCA(n_components=k_neighbors)
        pca.fit(centered)
        
        # 根据累计方差阈值判断维度
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        dim = np.searchsorted(cum_var, var_threshold) + 1
        local_dims[i] = dim

    return float(np.mean(local_dims)), float(np.std(local_dims)), local_dims.tolist()