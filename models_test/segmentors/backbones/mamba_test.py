from models.segmentors.backbones import AIITMamba

# ---------- 用法示例 ----------
if __name__ == "__main__":
    from registers import load_config, build_from_config
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)

    config = load_config("mamba.yaml")
    #print(CLASS_REGISTRY)
    model = build_from_config(config['mamba'])
    #model = AIITMamba()
    model = model.to(device)
    dummy = torch.randn(1, 3, 224, 224)
    dummy = dummy.to(device)
    out = model(dummy)
    for k, v in enumerate(out):
        print(f"{k:} -> {tuple(v.shape)}")