import torch
import torch.nn as nn
import torch.nn.functional as F
from .dasc import Block as DASBlock, DASSM


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class DASCDecoder(nn.Module):
    def __init__(self, encoder_dims, decoder_channels):
        super(DASCDecoder, self).__init__()

        self.pre_proj_layer4 = conv1x1(encoder_dims[-1], decoder_channels)
        self.pre_proj_layer3 = conv1x1(encoder_dims[-2], decoder_channels)
        self.pre_proj_layer2 = conv1x1(encoder_dims[-3], decoder_channels)
        self.pre_proj_layer1 = conv1x1(encoder_dims[-4], decoder_channels)

        self.post_proj_layer4 = conv1x1(encoder_dims[-1], decoder_channels)
        self.post_proj_layer3 = conv1x1(encoder_dims[-2], decoder_channels)
        self.post_proj_layer2 = conv1x1(encoder_dims[-3], decoder_channels)
        self.post_proj_layer1 = conv1x1(encoder_dims[-4], decoder_channels)

        self.fuse_layer4 = Concat(decoder_channels)
        self.fuse_layer3 = Concat(decoder_channels)
        self.fuse_layer2 = Concat(decoder_channels)
        self.fuse_layer1 = Concat(decoder_channels)

        self.st_block_4 = nn.Sequential(*[

            DASBlock(dim=decoder_channels, token_mixer = DASSM, head_dim = 16,
                     mlp_ratio=2.0, drop_path=0.0, ffnconv=False,
                     index=0, layerscale=False),

        ])
        self.st_block_3 = nn.Sequential(*[

            DASBlock(dim=decoder_channels, token_mixer = DASSM, head_dim = 16,
                     mlp_ratio=2.0, drop_path=0.0, ffnconv=False,
                     index=0, layerscale=False),

        ])
        self.st_block_2 = nn.Sequential(*[

            DASBlock(dim=decoder_channels, token_mixer = DASSM, head_dim = 16,
                     mlp_ratio=2.0, drop_path=0.0, ffnconv=False,
                     index=0, layerscale=False),

        ])
        self.st_block_1 = nn.Sequential(*[

            DASBlock(dim=decoder_channels, token_mixer = DASSM, head_dim = 16,
                     mlp_ratio=2.0, drop_path=0.0, ffnconv=False,
                     index=0, layerscale=False),

        ])

        self.smooth_layer_3 = ResBlock(in_channels=decoder_channels, out_channels=decoder_channels, stride=1)
        self.smooth_layer_2 = ResBlock(in_channels=decoder_channels, out_channels=decoder_channels, stride=1)
        # Retained for compatibility with existing model weights and parameter count.
        self.smooth_layer_1 = ResBlock(in_channels=decoder_channels, out_channels=decoder_channels, stride=1)

    def _upsample_add(self, x, y):
        _, _, H, W = y.size()
        return F.interpolate(x, size=(H, W), mode='bilinear') + y

    def forward(self, pre_features, post_features):
        *others, pre_feat_1, pre_feat_2, pre_feat_3, pre_feat_4 = pre_features
        *others, post_feat_1, post_feat_2, post_feat_3, post_feat_4 = post_features

        f4 = self.fuse_layer4(self.pre_proj_layer4(pre_feat_4), self.post_proj_layer4(post_feat_4))
        p4 = self.st_block_4(f4)

        f3 = self.fuse_layer3(self.pre_proj_layer3(pre_feat_3), self.post_proj_layer3(post_feat_3))
        p3 = self.st_block_3(f3)
        p3 = self._upsample_add(p4, p3)
        p3 = self.smooth_layer_3(p3)

        f2 = self.fuse_layer2(self.pre_proj_layer2(pre_feat_2), self.post_proj_layer2(post_feat_2))
        p2 = self.st_block_2(f2)
        p2 = self._upsample_add(p3, p2)
        p2 = self.smooth_layer_2(p2)

        f1 = self.fuse_layer1(self.pre_proj_layer1(pre_feat_1), self.post_proj_layer1(post_feat_1))
        p1 = self.st_block_1(f1)
        p1 = self._upsample_add(p2, p1)
        # Preserve the original sharing of smooth_layer_2 at the last stage.
        p1 = self.smooth_layer_2(p1)

        return p1


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Concat(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = Conv2dReLU(in_channels * 2, in_channels, 3, 1)

    def forward(self, m1, m2):
        fuse = self.conv(torch.cat([m1, m2], dim=1))

        return fuse


class Conv2dReLU(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
            stride=1,
            groups=1,
            use_batchnorm=True,
    ):

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=not (use_batchnorm),
        )
        relu = nn.ReLU(inplace=True)

        if use_batchnorm:
            bn = nn.BatchNorm2d(out_channels)

        else:
            bn = nn.Identity()

        super(Conv2dReLU, self).__init__(conv, bn, relu)
