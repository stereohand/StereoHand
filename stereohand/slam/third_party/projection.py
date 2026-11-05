"""Projection helper from M3 CameraTracker, commit 59d4b0c."""
import torch

def compute_idx_i2j_batched(pts_w, c2ws, K, H, W):
    """
    计算世界点云投影到 N 个相机视角的索引 (支持 Per-view pts_w)。
    
    Args:
        pts_w: (N, M, 3) 每个视角各自对应的世界坐标点
        c2ws:  (N, 4, 4) N 个视角的 Camera-to-World 矩阵
        K:     (3, 3) 相机内参
        H, W:  int 图像分辨率
    """
    N = c2ws.shape[0] 
    M = pts_w.shape[1] # 注意这里从 dim 1 获取 M
    device = pts_w.device

    # 1. 批量坐标系转换: World -> Cameras
    w2cs = torch.inverse(c2ws)
    R = w2cs[:, :3, :3] # (N, 3, 3)
    t = w2cs[:, :3, 3]  # (N, 3)

    # 批量投影变动点：
    # pts_w: (N, M, 3)
    # R.transpose(1, 2): (N, 3, 3)
    # t.unsqueeze(1): (N, 1, 3)
    # 结果 pts_c: (N, M, 3)
    # 计算逻辑：对于每个 batch i, 执行 pts_w[i] @ R[i].T + t[i]
    pts_c = pts_w @ R.transpose(1, 2) + t.unsqueeze(1)
    
    # 2. 投影到像素平面 (逻辑保持不变，因为 pts_c 依然是 (N, M, 3))
    x_c = pts_c[..., 0]
    y_c = pts_c[..., 1]
    z_c = pts_c[..., 2]
    
    z_safe = torch.where(z_c > 1e-3, z_c, torch.ones_like(z_c) * 1e-3)
    
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    u = (x_c / z_safe) * fx + cx
    v = (y_c / z_safe) * fy + cy
    
    # 3. 计算有效性掩码 (N, M)
    valid_mask = (u >= 0) & (u < W - 0.5) & \
                 (v >= 0) & (v < H - 0.5) & \
                 (z_c > 1e-3) 
    
    # 4. 生成索引
    u_idx = torch.round(torch.clamp(u, 0, W - 1)).long()
    v_idx = torch.round(torch.clamp(v, 0, H - 1)).long()
    
    idx_batched = v_idx * W + u_idx
    
    return idx_batched, valid_mask
