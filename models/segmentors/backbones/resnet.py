import torch.nn as nn
from torchvision import models
from registers import AIITModel


class AIITResnet(nn.Module, AIITModel):
    """
    封装 torchvision.models 中的 resnet18/34/50/101
    将主要组件拆分为独立变量，方便访问或修改
    """
    resnet_type = {"resnet18":[64, 128, 256, 512],
                   "resnet34":[64, 128, 256, 512],
                   "resnet50": [256, 512, 1024, 2048],
                   "resnet101": [256, 512, 1024, 2048],
                   }
    def __init__(self, name: str = "resnet18", pretrained: bool = True):
        super().__init__()
        assert name in ["resnet18", "resnet34", "resnet50", "resnet101"], \
            f"Unsupported model: {name}"

        self.out_dims = AIITResnet.resnet_type[name]
        # 1) 加载 torchvision 中的预定义 ResNet
        #base_model = getattr(models, name)(pretrained)
        base_model = getattr(models, name)(weights="IMAGENET1K_V1" if pretrained else None)

        # 2) 拆分每个部分
        self.conv1   = base_model.conv1
        self.bn1     = base_model.bn1
        self.relu    = base_model.relu
        self.maxpool = base_model.maxpool

        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4

        self.avgpool = base_model.avgpool
        self.fc      = base_model.fc

    def forward(self, x):
        """
        return_features=True 时，返回每个阶段的特征图
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        c1 = x

        x = self.maxpool(x)
        x = self.layer1(x)
        c2 = x

        x = self.layer2(x)
        c3 = x

        x = self.layer3(x)
        c4 = x

        x = self.layer4(x)
        c5 = x

        #pooled = self.avgpool(c5)
        #flattened = torch.flatten(pooled, 1)
        #out = self.fc(flattened)

        return tuple([c2, c3, c4, c5])


