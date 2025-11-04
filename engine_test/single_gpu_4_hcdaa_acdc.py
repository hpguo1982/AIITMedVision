import torch
import logging
from engine.single_gpu_trainer import AIITSingleGPUTrainer
from registers import load_config, build_from_config
from utils.logger import AIITLogger
from utils.import_utils import import_symbols
import_symbols("models")
import_symbols("datasets")
import_symbols("evals")


# ---------- 主程序 ----------
def main():

    data_configs = "../configs/datasets/acdc_config.yaml"
    model_config = "../configs/models/segmentors/hcdaa_net_4_acdc.yaml"
    schedule_config = "../configs/schedules/hcdaa_net_schedules.yaml"
    loss_config = "../configs/losses/hcdaa_net_4_acdc.yaml"
    eval_config = "../configs/evals/acdc.yaml"

    schedule = load_config(schedule_config)
    logger = build_from_config(schedule["logger"])

    trainer = AIITSingleGPUTrainer(
        data_cfg_path=data_configs,
        model_cfg_path=model_config,
        loss_cfg_path=loss_config,
        eval_cfg_path=eval_config,
        schedule_cfg_path=schedule_config,
        logger=logger
        )
    trainer.train()

    # print(f"Epoch [{epoch}/{max_epochs}] "
    #       f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
    #       f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
    #
    # torch.save(model.state_dict(), "mnist_model.pth")
    # print("模型已保存到 mnist_model.pth")


if __name__ == "__main__":
    main()