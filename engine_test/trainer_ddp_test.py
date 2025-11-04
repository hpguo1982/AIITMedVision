import torch
import torch.multiprocessing as mp
from engine import AIITTrainerDDP
from utils.import_utils import import_symbols
import_symbols("models")
import_symbols("datasets")
import_symbols("evals")




def run_worker(rank, world_size):
    import os
    """启动多进程训练"""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"

    os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
    data_configs = "../configs/datasets/acdc_ddp_config.yaml"
    model_config = "../configs/models/segmentors/hcdaa_net.yaml"
    schedule_config = "../configs/schedules/hcdaa_net_schedules.yaml"
    losses_config = "../configs/losses/hcdaa_net_loss.yaml"
    evals_config = "../configs/evals/dice.yaml"
    trainer = AIITTrainerDDP(
        rank,
        world_size,
        data_cfg_path=data_configs,
        model_cfg_path=model_config,
        losses_cfg_path=losses_config,
        evals_cfg_path=evals_config,
        schedule_cfg_path=schedule_config,
        use_amp=False)
    trainer.train()


def main():


    world_size = torch.cuda.device_count()
    #world_size = 1
    #args = [1]
    mp.spawn(run_worker, args=(world_size, ), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
