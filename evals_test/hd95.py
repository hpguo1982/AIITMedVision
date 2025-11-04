from evals import AIITGlobalDice, AIITMacroDice, AIITHD95
from models.segmentors.decoders.hcdaa import AIITHcdaaDecoder
#import models

# ---------- 用法示例 ----------
if __name__ == "__main__":
    from registers import load_config, build_from_config
    import torch

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)

    config = load_config("hd95.yaml")
    evals = build_from_config(config['evals'])
    #model = model.to(device)
    dummy = torch.randn(5, 1, 28, 28)
    pred = dummy.to(device)

    dummy = torch.randint(0, 2, (5, 28, 28))
    label = dummy.to(device)

    results = evals(pred, label)
    print(evals.metric_name)
    print(evals.metric_value)
    print(evals.description)

