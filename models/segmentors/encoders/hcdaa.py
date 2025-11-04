import torch
from torch import nn
from torch.nn import Module
from models.segmentors.encoders.encoder import AIITEncoder
from typing import Any
from models.segmentors.encoders.libs import CCMix
from models.segmentors.backbones import AIITHcs


class AIITHcdaaEncoder(AIITEncoder):

    def __init__(self, backbone: AIITHcs,
                 img_size=[224, 224],
                 in_dims=[96, 192, 384, 768],
                 **kwargs: Any):

        super().__init__(backbone, **kwargs)

        # ===== CCMix 配置 =====
        assert (img_size[0]//224 == img_size[0]/224 and
                img_size[1]//224 == img_size[1]/224 or
                img_size[0] // 256 == img_size[0] / 256 and
                img_size[1] // 256 == img_size[1] / 256
                ), "图像的尺寸应该为224的整数倍的方阵"
        assert backbone.out_dims == in_dims,  "backbone输出的尺寸与输入尺寸不一致"

        # ===== CCMix 配置 =====
        size = img_size[0]//4
        target_sizes = (size, size//2, size//4, size//8)  #if class_type == "multiclass" else (64*ratio, 32*ratio, 16*ratio, 8*ratio)
        self.ccm = nn.ModuleList([
            CCMix(in_dims=[dim], target_dim=dim, target_size=size)
            for dim, size in zip(in_dims, target_sizes)
        ])

    def _to_channel_first(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.channel_first else x.permute(0, 3, 1, 2)

    def forward(self, x):

        ret = []

        x = self.backbone(x)
        for i, x_i in enumerate(x):
            ret.append(self.ccm[i](x_i))
        #ret.reverse()
        return tuple(ret)






