import losses
# ---------- 用法示例 ----------
if __name__ == "__main__":
    from registers import load_config, build_from_config
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)

    config = load_config("cross_entropy_loss.yaml")
    loss = build_from_config(config['cross_entropy_loss'])

    #loss = model.to(device)
    x = torch.randn(1, 7, 224, 224)
    y = torch.randint(0, 7, size = (1, 224, 224))
    x = x.to(device)
    y = y.to(device)

    print(loss(x, y))