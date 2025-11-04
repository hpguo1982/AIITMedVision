from __future__ import annotations
from . import AIITDecoder
from collections import OrderedDict
import torch
import torch.nn as nn
from einops import rearrange
from ..backbones.rgvss import RGVSSBlock, LayerNorm2d, Linear2d
from typing import Sequence, Type, Optional
from ..backbones import AIITMambaVision


class MSConv(nn.Module):
    def __init__(self, dim: int, kernel_sizes: Sequence[int] = (1, 3, 5)) -> None:
        super(MSConv, self).__init__()
        self.dw_convs = nn.ModuleList([
            nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=False)
            for kernel_size in kernel_sizes
        ])


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + sum([conv(x) for conv in self.dw_convs])

class MS_MLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Type[nn.Module] = nn.GELU,
        drop: float = 0.,
        channels_first: bool = False,
        kernel_sizes: Sequence[int] = (1, 3, 5),
    ) -> None:
        super(MS_MLP, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        Linear = Linear2d if channels_first else nn.Linear

        self.fc1 = Linear(in_features, hidden_features)
        self.act = act_layer()
        self.multiscale_conv = MSConv(hidden_features, kernel_sizes=kernel_sizes)
        self.fc2 = Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.multiscale_conv(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class RGVSS(nn.Sequential):
    def __init__(
        self,
        dim: int,
        depth: int,
        drop_path: Sequence[float] | float = 0.0,
        use_checkpoint: bool = False,
        norm_layer: Type[nn.Module] = LayerNorm2d,
        channel_first: bool = True,
        ssm_d_state: int = 1,
        ssm_ratio: float = 1.0,
        ssm_dt_rank: str = "auto",
        ssm_act_layer: Type[nn.Module] = nn.SiLU,
        ssm_conv: int = 3,
        ssm_conv_bias: bool = False,
        ssm_drop_rate: float = 0.0,
        ssm_init: str = "v0",
        forward_type: str = "v05_noz",
        mlp_ratio: float = 4.0,
        mlp_act_layer: Type[nn.Module] = nn.GELU,
        mlp_drop_rate: float = 0.0,
        gmlp: bool = False,
        MS_FFN: bool = False
    ) -> None:
        blocks = []
        for d in range(depth):
            blocks.append(RGVSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[d] if isinstance(drop_path, Sequence) else drop_path,
                norm_layer=norm_layer,
                channel_first=channel_first,
                ssm_d_state=ssm_d_state,
                ssm_ratio=ssm_ratio,
                ssm_dt_rank=ssm_dt_rank,
                ssm_act_layer=ssm_act_layer,
                ssm_conv=ssm_conv,
                ssm_conv_bias=ssm_conv_bias,
                ssm_drop_rate=ssm_drop_rate,
                ssm_init=ssm_init,
                forward_type=forward_type,
                mlp_ratio=mlp_ratio,
                mlp_act_layer=mlp_act_layer,
                mlp_drop_rate=mlp_drop_rate,
                gmlp=gmlp,
                use_checkpoint=use_checkpoint,
                customized_mlp=MS_MLP,
                MS_FFN=MS_FFN
            ))

        super(RGVSS, self).__init__(OrderedDict(
            blocks=nn.Sequential(*blocks),
        ))
        super(RGVSS, self).__init__(OrderedDict(
            blocks=nn.Sequential(*blocks),
        ))

class LKPE(nn.Module):
    def __init__(self, dim: int, dim_scale: int = 2, norm_layer: Type[nn.Module] = nn.LayerNorm):
        super(LKPE, self).__init__()
        self.dim = dim
        self.expand = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True),
            nn.BatchNorm2d(dim * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2, bias=True)
        )
        self.norm = norm_layer(dim // dim_scale)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.expand(x)
        x = rearrange(x, pattern="b c h w -> b h w c")
        B, H, W, C = x.shape
        x = x.view(B, H, W, C)
        x = rearrange(x, pattern="b h w (p1 p2 c)-> b (h p1) (w p2) c", p1=2, p2=2, c=C // 4)
        x = x.view(B, -1, C // 4)
        x = self.norm(x)
        x = x.reshape(B, H * 2, W * 2, C // 4)
        x = rearrange(x, pattern="b h w c -> b c h w")
        return x

class FLKPE(nn.Module):
    def __init__(
        self,
        dim: int,
        num_classes: int,
        dim_scale: int = 4,
        norm_layer: Type[nn.Module] = nn.LayerNorm
    ):
        super(FLKPE, self).__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Sequential(
            nn.Conv2d(dim, dim * 16, kernel_size=1, bias=True),
            nn.BatchNorm2d(dim * 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim * 16, dim * 16, kernel_size=3, padding=1, groups=dim * 16, bias=True)
        )

        self.output_dim = dim
        self.norm = norm_layer(self.output_dim)
        self.out = nn.Conv2d(self.output_dim, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.expand(x)

        x = rearrange(x, pattern="b c h w -> b h w c")
        B, H, W, C = x.shape

        x = rearrange(x, pattern="b h w (p1 p2 c)-> b (h p1) (w p2) c", p1=self.dim_scale, p2=self.dim_scale, c=C // (self.dim_scale ** 2))
        x = x.view(B, -1, self.output_dim)
        x = self.norm(x)
        x = x.reshape(B, H * self.dim_scale, W * self.dim_scale, self.output_dim)

        x = rearrange(x, pattern="b h w c -> b c h w")
        return self.out(x)

class DAFA(nn.Module):
    def __init__(self, channel):
        super(DAFA, self).__init__()
        self.pre_low_conv = nn.Conv2d(
            in_channels=channel,
            out_channels=channel,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.pre_high_conv = nn.Conv2d(
            in_channels=channel,
            out_channels=channel,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.SE_add = nn.Sequential(
            nn.Conv2d(channel, channel, 1, 1, 0),
            nn.ReLU(),
            nn.Conv2d(channel, channel, 1, 1, 0),
            nn.Sigmoid()
        )
        self.SE_diff = nn.Sequential(
            nn.Conv2d(channel, channel, 1, 1, 0),
            nn.ReLU(),
            nn.Conv2d(channel, channel, 1, 1, 0),
            nn.Sigmoid()
        )
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
    def forward(self, low_feature, high_feature):
        # [B,C,H,Wl] + [B,C,H,W] -> [B,C,H,W]
        pre_low_feature = self.pre_low_conv(low_feature)  # 先经过3*3卷积
        pre_high_feature = self.pre_high_conv(high_feature)
        add = pre_low_feature + pre_high_feature  # 计算侧面连接和边缘
        diff = pre_low_feature - pre_high_feature

        intermedia_add = add
        intermedia_diff = diff
        SE_add = intermedia_add * self.SE_add(
            torch.mean(intermedia_add, dim=[2, 3], keepdims=True)) + intermedia_add

        SE_diff = intermedia_diff * self.SE_diff(intermedia_diff) + intermedia_diff

        result_low_feature = self.alpha * SE_add + self.beta * SE_diff
        return result_low_feature

class DAFA_RG_VSS(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        drop_path: Sequence[float] | float,
    ) -> None:
        super().__init__()
        self.up = LKPE(in_channels)

        # 用 ModuleDict 管理不同通道对应的 DAFF
        self.daff_map = nn.ModuleDict({
            "96": DAFA(channel=96),
            "192": DAFA(channel=192),
            "384": DAFA(channel=384),
        })

        self.rgvss_layer = RGVSS(
            dim=out_channels,
            depth=depth,
            drop_path=drop_path,
            MS_FFN=True
        )

    def forward(self, input: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        out = self.up(input)
        key = str(out.shape[1])

        # 检查 key 是否在 daff_map 里
        if key in self.daff_map:
            out = self.daff_map[key](skip, out)

        out = self.rgvss_layer(out)
        return out

class AIITHcdaaDecoder(AIITDecoder):

    def __init__(
        self,
        num_classes: int,
        in_dims: Sequence[int] = [96, 192, 384, 768],
        depths: Sequence[int] = [2, 2, 2, 2],
        drop_path_rate: float = 0.2,
        mambaVision_type: str = "mamba_vision_S"
    ) -> None:
        super().__init__()


        mambavision = AIITMambaVision(mambaVision_type=mambaVision_type,
                                      model_path=None,
                                      pretrained=False)
        # 全局关联感知orrelation-Aware Aggregation(CAA):在最后一层
        self.attention = mambavision.layer3.blocks[-1]
        in_channels = out_channels = in_dims[0]
        self.cbr1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.avg_pool = nn.AvgPool2d(3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.cbr2 = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        dpr = [x.item() for x in torch.linspace(drop_path_rate, 0, (len(in_dims) - 1) * 2)]
        #Dual-path Adaptive Feature Aggregation (DAFA) and
        self.dafa_rg_vss_layers = nn.ModuleList()
        for i in range(1, len(in_dims)):
            self.dafa_rg_vss_layers.append(
                DAFA_RG_VSS(
                    in_channels=in_dims[i - 1],
                    out_channels=in_dims[i],
                    depth=depths[i],
                    drop_path=dpr[sum(depths[: i - 1]): sum(depths[: i])],

                ))

        #upsample (output)
        self.up = nn.Sequential(FLKPE(in_dims[-1], num_classes))
        self.num_classes = num_classes


    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        feature = x0 = features[0]

        # 全局关联感知orrelation-Aware Aggregation(CAA)
        n, c, h, w = x0.shape
        x0 = x0.permute(0, 2, 3, 1)  # (n, 7, 7, 768)
        x0 = x0.reshape(n, h*w, c)  # (n, 49, 768)
        x0 = self.attention(x0)
        x0 = x0.reshape(n, h, w, c)
        x0 = x0.permute(0, 3, 1, 2)
        weight = torch.sigmoid(self.cbr1(x0))

        avg = self.avg_pool(feature)
        maxv = self.max_pool(feature)
        avg = avg.mul(weight)
        max = maxv.mul(weight)
        out = torch.cat((avg, max), 1)
        out = self.cbr2(out)

        #融合(DAFA)+增强(RG-VSS)
        for i, layer in enumerate(self.dafa_rg_vss_layers):
            out = layer(out, features[i+1])

        out=self.up(out)
        return out
