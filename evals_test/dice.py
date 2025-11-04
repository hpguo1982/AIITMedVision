from evals import AIITGlobalDice, AIITMacroDice
from models.segmentors.decoders.hcdaa import AIITHcdaaDecoder
#import models

# ---------- 用法示例 ----------
if __name__ == "__main__":
    from registers import load_config, build_from_config
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)

    config = load_config("dice.yaml")
    eval = build_from_config(config['evals'])
    #model = model.to(device)
    dummy = torch.randn(5, 4, 28, 28)
    pred = dummy.to(device)

    dummy = torch.randint(0, 4, (5, 28, 28))
    label = dummy.to(device)

    results = eval(pred, label)
    print(eval.metric_name)
    print(eval.metric_value)
    print(eval.description)

