import torch
import torch.nn as nn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        att = self.conv(concat)
        att = self.sigmoid(att)
        return x * att


class STAAdapter(nn.Module):
    def __init__(self, blk) -> None:
        super(STAAdapter, self).__init__()
        self.block = blk
        dim = blk.attn.qkv.in_features
        self.reduction_dim = 64

        self.prompt_in1 = nn.Sequential(
            nn.Linear(dim, self.reduction_dim),
            nn.GELU(),
        )
        self.prompt_out1 = nn.Sequential(
            nn.Linear(self.reduction_dim, dim),
            nn.GELU()
        )

        self.prompt_in2 = nn.Sequential(
            nn.Linear(dim, self.reduction_dim),
            nn.GELU(),
        )
        self.prompt_out2 = nn.Sequential(
            nn.Linear(self.reduction_dim, dim),
            nn.GELU()
        )

        self.spaa1 = SpatialAttention()

        self.spaa2 = SpatialAttention()

    def forward(self, x1, x2):
        prompt1 = self.prompt_in1(x1).permute(0, 3, 1, 2).contiguous()
        prompt2 = self.prompt_in2(x2).permute(0, 3, 1, 2).contiguous()

        prompt1_reduction = prompt1
        prompt2_reduction = prompt2

        prompt1 = self.spaa1(torch.abs(prompt1_reduction - prompt2_reduction))
        prompt2 = self.spaa2(torch.abs(prompt1_reduction - prompt2_reduction))

        prompt1 = prompt1.permute(0, 2, 3, 1).contiguous()
        prompt2 = prompt2.permute(0, 2, 3, 1).contiguous()

        prompt1 = self.prompt_out1(prompt1)
        prompt2 = self.prompt_out2(prompt2)

        promped1 = x1 + prompt1
        promped2 = x2 + prompt2

        net1 = self.block(promped1)
        net2 = self.block(promped2)

        return net1, net2
