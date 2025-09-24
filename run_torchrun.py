# coding=utf-8

import os
import sys
from datetime import timedelta

import numpy as np
from tqdm import tqdm
from loguru import logger

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torchvision
import torchvision.transforms as transforms


WORKSPACE = os.path.realpath(os.path.dirname(__file__))


class AlexNet(nn.Module):
    def __init__(self, num_classes=10, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            # 使用stride=4以减少输出的高度和宽度
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 减小卷积窗口，使用padding=2来使得输入与输出的高和宽一致，且增大输出通道数
            nn.Conv2d(in_channels=64, out_channels=192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 使用三个连续的卷积层和一个较小的卷积窗口
            nn.Conv2d(in_channels=192, out_channels=384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # 使用汇聚层来减小输入的高和宽
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(6, 6))
        self.classifier = nn.Sequential(
            # 使用dropout层来减轻过拟合
            nn.Dropout(p=dropout),
            nn.Linear(in_features=256*6*6, out_features=4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=4096, out_features=4096),
            nn.ReLU(inplace=True),
            # 输出层
            nn.Linear(in_features=4096, out_features=num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        return x


class Script:
    def __init__(self):
        self.store_dir = f'{WORKSPACE}/store'

        self.device = torch.device('cpu')
        if torch.cuda.is_available():
            self.device_id = torch.cuda.current_device()
            self.device = torch.device(f'cuda:{self.device_id}')

        self.learning_rate = 1e-2
        self.epoch_size = 30
        self.batch_size = 50

        self.num_workers = 4
        self.init_params = dict(
            num_classes=10,
        )

    def do_train(self):
        os.makedirs(f'{self.store_dir}/model', exist_ok=True)
        os.makedirs(f'{self.store_dir}/dataset', exist_ok=True)

        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=5))

        model = AlexNet(**self.init_params).to(self.device)
        model = DDP(model)

        num_params = sum(param.numel() for param in model.parameters())
        logger.info(f'NUMBER OF PARAMETERS: {num_params}')
        for key, value in self.init_params.items():
            logger.info(f'INIT PARAMS: {key} = {value}')

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate, momentum=0.9)

        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        train_data = torchvision.datasets.CIFAR10(root=f'{self.store_dir}/dataset', train=True, download=True, transform=transform)
        distribute_sampler = DistributedSampler(train_data, shuffle=True, drop_last=True)
        train_loader = DataLoader(train_data, batch_size=self.batch_size, num_workers=self.num_workers, drop_last=True, sampler=distribute_sampler)

        dist.barrier()
        model.train()
        for epoch in range(self.epoch_size):
            dist.barrier()
            train_loader.sampler.set_epoch(epoch)
            train_losses = []
            logger.info(f'epoch {str(epoch+1).zfill(3)} training')
            for tensors, labels in tqdm(train_loader):
                tensors, labels = tensors.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = model(tensors)
                loss = criterion(outputs, labels)
                train_losses.append(loss.item())
                loss.backward()
                optimizer.step()

            train_loss = np.average(train_losses)
            logger.info(f'epoch {str(epoch+1).zfill(3)} train loss: {train_loss:.6f}')

            if dist.get_rank() == 0:
                data = dict(epochs=epoch+1, train_loss=train_loss, model=model.module.state_dict(), init=self.init_params)
                ckpt_file = f'{self.store_dir}/model/alexnet-epoch-{str(epoch+1).zfill(3)}.pt'
                torch.save(data, ckpt_file)
                logger.info(f'epoch {str(epoch+1).zfill(3)} checkpoint saved')

        dist.destroy_process_group()

    def run(self):
        self.do_train()


if __name__ == '__main__':
    logging_format = '<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level}</level> | <level>{message}</level>'
    os.environ.setdefault('LOGURU_FORMAT', logging_format)
    logger.remove()
    logger.add(sys.stderr, format=os.environ.get('LOGURU_FORMAT'))

    script = Script()
    script.run()
