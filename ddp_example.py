import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from utils.import_utils import import_symbols

import_symbols("models")
import_symbols("datasets")
import_symbols("evals")

from engine.trainer_ import DDPTrainerTest


# ====== 简单数据集 ======
class RandomDataset(Dataset):
    def __init__(self, size=1000, length=10):
        self.len = size
        self.data = torch.randn(size, length)

    def __getitem__(self, index):
        return self.data[index], torch.tensor(1.0)  # 伪标签

    def __len__(self):
        return self.len


# ====== 模型 ======
class SimpleModel(nn.Module):
    def __init__(self, in_dim=10, out_dim=1):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc(x)


# ====== 训练器类 ======
class DDPTrainer:
    def __init__(self, world_size, epochs=5, batch_size=32, lr=0.01):
        self.world_size = world_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def setup(self, rank):
        """初始化分布式环境"""
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            world_size=self.world_size,
            rank=rank
        )
        torch.manual_seed(0)
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        return device

    def cleanup(self):
        """销毁分布式环境"""
        dist.destroy_process_group()

    def train_worker(self, rank):
        """单个进程的训练逻辑"""
        print(f"[Rank {rank}] starting training...")
        device = self.setup(rank)

        # 数据集 + 分布式采样器
        dataset = RandomDataset(size=5000)
        sampler = DistributedSampler(dataset, num_replicas=self.world_size, rank=rank, shuffle=True)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, sampler=sampler)

        # 模型 + DDP
        model = SimpleModel().to(device)
        ddp_model = DDP(model, device_ids=[rank])

        criterion = nn.MSELoss()
        optimizer = optim.SGD(ddp_model.parameters(), lr=self.lr)

        # 训练循环
        for epoch in range(self.epochs):
            sampler.set_epoch(epoch)
            epoch_loss = 0.0
            for batch, (data, target) in enumerate(dataloader):
                data = data.to(device)
                target = target.to(device)

                optimizer.zero_grad()
                output = ddp_model(data)
                loss = criterion(output, target.unsqueeze(1))
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
            print(f"[Rank {rank}] Epoch {epoch}, Loss: {epoch_loss/len(dataloader):.4f}")

        self.cleanup()

    def run(self):
        """启动多进程训练"""
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29500"

        mp.spawn(self.train_worker, args=(), nprocs=self.world_size, join=True)

data_configs = "./configs/datasets/acdc_ddp_config.yaml"
model_config = "./models_test/segmentors/backbones/resnet.yaml"#"./configs/models/segmentors/hcdaa_net.yaml"
loss_config = "./configs/losses/hcdaa_net_loss.yaml"
eval_config = "./configs/evals/dice.yaml"
schedule_config = "./configs/schedules/hcdaa_net_schedules.yaml"

def run_worker(rank, world_size):
    import os
    """启动多进程训练"""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"

    # data_configs = "./configs/datasets/acdc_ddp_config.yaml"
    # model_config = "./models_test/segmentors/backbones/resnet.yaml"#"./configs/models/segmentors/hcdaa_net.yaml"
    # schedule_config = "./configs/schedules/hcdaa_net_schedules.yaml"
    # losses_config = "./configs/losses/hcdaa_net_loss.yaml"
    # evals_config = "./configs/evals/dice.yaml"
    trainer = DDPTrainerTest(rank, world_size, data_configs, model_config, loss_config, eval_config, schedule_config, epochs=5, lr=0.01)
    trainer.train_worker()
    trainer.cleanup()

# ====== 主入口 ======
if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    mp.spawn(run_worker, args=(world_size, ), nprocs=world_size, join=True)

