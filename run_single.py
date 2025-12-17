# coding=utf-8

import os
import sys

import numpy as np
from tqdm import tqdm
from loguru import logger

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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

        self.num_workers = 2
        self.init_params = dict(
            num_classes=10,
        )

    def do_train(self):
        os.makedirs(f'{self.store_dir}/model', exist_ok=True)
        os.makedirs(f'{self.store_dir}/dataset', exist_ok=True)

        model = AlexNet(**self.init_params).to(self.device)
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
        train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

        model.train()
        for epoch in range(self.epoch_size):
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

            data = dict(epochs=epoch+1, train_loss=train_loss, model=model.state_dict(), init=self.init_params)
            ckpt_file = f'{self.store_dir}/model/alexnet-epoch-{str(epoch+1).zfill(3)}.pt'
            torch.save(data, ckpt_file)
            logger.info(f'epoch {str(epoch+1).zfill(3)} checkpoint saved')

    def do_eval(self, epoch=1):
        checkpoint = torch.load(f'{self.store_dir}/model/alexnet-epoch-{str(epoch).zfill(3)}.pt', weights_only=False)
        model = AlexNet(**checkpoint['init']).to(self.device)
        model.load_state_dict(checkpoint['model'])
        criterion = nn.CrossEntropyLoss().to(self.device)

        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        eval_data = torchvision.datasets.CIFAR10(root=f'{self.store_dir}/dataset', train=False, download=True, transform=transform)
        eval_loader = DataLoader(eval_data, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

        logger.info('model evaluating')
        eval_losses = []
        model.eval()
        with torch.no_grad():
            for tensors, labels in tqdm(eval_loader):
                tensors, labels = tensors.to(self.device), labels.to(self.device)
                outputs = model(tensors)
                loss = criterion(outputs, labels)
                eval_losses.append(loss.item())

        eval_loss = np.average(eval_losses)
        logger.info(f'epoch {str(epoch).zfill(3)} eval loss: {eval_loss:.6f}')

    def run(self):
        self.do_train()
        self.do_eval(epoch=self.epoch_size)


if __name__ == '__main__':
    logging_format = '<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level}</level> | <level>{message}</level>'
    os.environ.setdefault('LOGURU_FORMAT', logging_format)
    logger.remove()
    logger.add(sys.stderr, format=os.environ.get('LOGURU_FORMAT'))

    script = Script()
    script.run()
