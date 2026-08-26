"""
RegDGCNN -- Dynamic Graph CNN regression head, reproduced from the
DrivAerNet benchmark (Wang et al. 2019 DGCNN + a scalar regression head).

Implemented in pure PyTorch (batched kNN via torch.cdist) so it runs with
just `torch` installed -- no torch-geometric build/CUDA-toolchain headaches
on a Windows laptop.

Input:  (B, N, 3) point clouds
Output: (B,) predicted Cd (or (B, 2) if predicting Cd and Cl together)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """
    x: (B, C, N) features (here typically raw xyz, C=3, on layer 1)
    returns idx: (B, N, k) indices of the k nearest neighbors of each point
    """
    inner = -2 * torch.matmul(x.transpose(2, 1), x)          # (B, N, N)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)               # (B, 1, N)
    pairwise_dist = -xx - inner - xx.transpose(2, 1)           # negative squared distance
    idx = pairwise_dist.topk(k=k, dim=-1)[1]                   # (B, N, k)
    return idx


def get_graph_feature(x: torch.Tensor, k: int, idx: torch.Tensor = None) -> torch.Tensor:
    """
    Builds the EdgeConv input feature: for each point, concatenate
    [neighbor_feature - point_feature, point_feature] across its k neighbors.
    x: (B, C, N) -> returns (B, 2*C, N, k)
    """
    B, C, N = x.size()
    if idx is None:
        idx = knn(x, k=k)  # (B, N, k)

    device = x.device
    idx_base = torch.arange(0, B, device=device).view(-1, 1, 1) * N
    idx = idx + idx_base
    idx = idx.view(-1)

    x_t = x.transpose(2, 1).contiguous()               # (B, N, C)
    feature = x_t.view(B * N, -1)[idx, :]               # (B*N*k, C)
    feature = feature.view(B, N, k, C)
    x_t = x_t.view(B, N, 1, C).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x_t, x_t), dim=3)     # (B, N, k, 2C)
    feature = feature.permute(0, 3, 1, 2).contiguous()   # (B, 2C, N, k)
    return feature


class RegDGCNN(nn.Module):
    def __init__(self, k: int = 20, emb_dims: int = 512, dropout: float = 0.4, output_dim: int = 1):
        super().__init__()
        self.k = k

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.LeakyReLU(negative_slope=0.2),
            )

        self.conv1 = conv_block(3 * 2, 64)
        self.conv2 = conv_block(64 * 2, 64)
        self.conv3 = conv_block(64 * 2, 128)
        self.conv4 = conv_block(128 * 2, 256)

        self.conv5 = nn.Sequential(
            nn.Conv1d(64 + 64 + 128 + 256, emb_dims, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dims),
            nn.LeakyReLU(negative_slope=0.2),
        )

        self.regressor = nn.Sequential(
            nn.Linear(emb_dims * 2, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(dropout),
            nn.Linear(256, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x comes in as (B, N, 3) -> conv layers want (B, C, N)
        x = x.transpose(2, 1)  # (B, 3, N)
        B, _, N = x.size()

        x1 = self.conv1(get_graph_feature(x, k=self.k)).max(dim=-1, keepdim=False)[0]
        x2 = self.conv2(get_graph_feature(x1, k=self.k)).max(dim=-1, keepdim=False)[0]
        x3 = self.conv3(get_graph_feature(x2, k=self.k)).max(dim=-1, keepdim=False)[0]
        x4 = self.conv4(get_graph_feature(x3, k=self.k)).max(dim=-1, keepdim=False)[0]

        x_cat = torch.cat((x1, x2, x3, x4), dim=1)   # (B, 64+64+128+256, N)
        x_cat = self.conv5(x_cat)                     # (B, emb_dims, N)

        max_pool = F.adaptive_max_pool1d(x_cat, 1).view(B, -1)
        avg_pool = F.adaptive_avg_pool1d(x_cat, 1).view(B, -1)
        global_feat = torch.cat((max_pool, avg_pool), dim=1)  # (B, 2*emb_dims)

        out = self.regressor(global_feat)
        return out.squeeze(-1)  # (B,) when output_dim == 1


if __name__ == "__main__":
    # quick shape sanity check
    model = RegDGCNN(k=20, emb_dims=512)
    dummy = torch.randn(2, 2048, 3)
    out = model(dummy)
    print("output shape:", out.shape)  # expect (2,)
