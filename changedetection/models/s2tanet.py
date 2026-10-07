import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbones.build import build_sam2_image_encoder
from .adapters import STAAdapter
from .decoder import DASCDecoder


class S2TANet(nn.Module):
    def __init__(self, checkpoint_path=None, init_device="cuda") -> None:
        super(S2TANet, self).__init__()
        model_cfg = "sam2_hiera_l"
        self.encoder = build_sam2_image_encoder(model_cfg, checkpoint_path, device=init_device)

        for param in self.encoder.parameters():
            param.requires_grad = False
        blocks = []
        for block in self.encoder.blocks:
            blocks.append(
                STAAdapter(block)
            )
        self.encoder.blocks = nn.Sequential(
            *blocks
        )

        self.decoder = DASCDecoder(
            encoder_dims=[144, 288, 576, 1152],
            decoder_channels=128
        )

        self.head = nn.Conv2d(128, 1, kernel_size=1)

    def forward(self, x1, x2):

        x1 = self.encoder.patch_embed(x1)
        x2 = self.encoder.patch_embed(x2)

        feats_SAM_A = []
        feats_SAM_B = []

        x1 = x1 + self.encoder._get_pos_embed(x1.shape[1:3])
        x2 = x2 + self.encoder._get_pos_embed(x2.shape[1:3])

        for i, blk in enumerate(self.encoder.blocks):
            x1, x2 = blk(x1, x2)

            if (i == self.encoder.stage_ends[-1]) or (
                    i in self.encoder.stage_ends and self.encoder.return_interm_layers
            ):
                feats1 = x1.permute(0, 3, 1, 2)
                feats2 = x2.permute(0, 3, 1, 2)
                feats_SAM_A.append(feats1)
                feats_SAM_B.append(feats2)

        x = self.decoder(feats_SAM_A, feats_SAM_B)

        out = F.interpolate(self.head(x), scale_factor=4, mode='bilinear')
        out = torch.sigmoid(out)
        return out


# Same architecture under its original experiment name.
SAM2UNet_bcd_DAMamba_Decoder_adapter64differfusion_reduction_spaa = S2TANet
