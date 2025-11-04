from . import AIITResnet
from . import AIITMamba
from registers import AIITModel
from torch import nn
import torch


class AIITHcs(nn.Module, AIITModel):
    """
    Mamba for versions of tiny_0230s and build_small_0229s
    """

    def __init__(self, mamba: AIITMamba,
                 resnet: AIITResnet,
                 mamba_dims=[96, 192, 384, 768],
                 res_dims=[64, 128, 256, 512],
                 ) -> None:
        super().__init__()

        assert mamba is not None and resnet is not None, "mamba and resnet must be init"
        assert mamba.out_dims == mamba_dims, "mamba的输出通道数与参数不一致"
        assert resnet.out_dims == res_dims, "resnet的输出通道数与参数不一致"

        self.in_channel = 3
        self.mamba_dims = mamba_dims
        self.res_dims = res_dims


        self.out_dims = mamba_dims
        self.channel_first = mamba.channel_first
        # Patch embedding + stem
        self.layer0 = nn.Sequential(*mamba.layer0)
        self.layer1 = nn.Sequential(*mamba.layer1)
        self.mamba_layers = nn.Sequential(*mamba.layers)
        self.downsamples = nn.Sequential(*mamba.downsamples)


        self.res_layers = nn.Sequential(
            self._make_residual_block(in_ch=self.mamba_dims[0], mid_ch=self.res_dims[0], res_layer=resnet.layer1),
            self._make_residual_block(in_ch=self.mamba_dims[1], mid_ch=self.res_dims[1], res_layer=resnet.layer2[1:]),
            self._make_residual_block(in_ch=self.mamba_dims[2], mid_ch=self.res_dims[2], res_layer=resnet.layer3[1:]),
            self._make_residual_block(in_ch=self.mamba_dims[3], mid_ch=self.res_dims[3], res_layer=resnet.layer4[1:]),
        )

        self.num_layers = 4

    def _make_residual_block(self, in_ch: int, mid_ch: int, res_layer: nn.Module) -> nn.Sequential:
        """ 构建 ResNet 增强模块 """
        return nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.ReLU(inplace=True),
            res_layer,
            nn.Conv2d(mid_ch, in_ch, 1, bias=False),
            nn.ReLU(inplace=True)
        )

    def _to_channel_first(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.channel_first else x.permute(0, 3, 1, 2)

    def forward(self, x):

        # if x.shape[1] == 1:
        #     x = x.repeat(1, self.in_channel, 1, 1)

        ret = []
        x = self.layer0(x)
        x = self.layer1(x)

        for i in range(self.num_layers):
            residual = x
            x = self.res_layers[i](x) + residual
            x = self.mamba_layers[i](x)
            ret.append(self._to_channel_first(x))
            x = self.downsamples[i](x)

        return ret

