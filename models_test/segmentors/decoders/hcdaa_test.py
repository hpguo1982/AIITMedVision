
from models.segmentors.decoders.hcdaa import AIITHcdaaDecoder
#import models

# ---------- 用法示例 ----------
if __name__ == "__main__":
    from registers import load_config, build_from_config
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)

    config = load_config("hcdaa.yaml")
    model = build_from_config(config['decoder'])
    model = model.to(device)
    outs = []
    dummy = torch.randn(1, 768, 7, 7)
    dummy = dummy.to(device)
    outs.append(dummy)
    dummy = torch.randn(1, 384, 14, 14)
    dummy = dummy.to(device)
    outs.append(dummy)
    dummy = torch.randn(1, 192, 28, 28)
    dummy = dummy.to(device)
    outs.append(dummy)
    dummy = torch.randn(1, 96, 56, 56)
    dummy = dummy.to(device)
    outs.append(dummy)
    out = model(outs)
    for k, v in enumerate(out):
        print(f"{k:} -> {tuple(v.shape)}")
    #print(model)