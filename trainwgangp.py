#准备活动
#from google.colab import drive
#drive.mount('/content/drive')
#!pip install torch
#!pip install torch-gpu
#!unzip "/content/drive/MyDrive/Final-GAN.zip" -d "/content/drive/MyDrive/" # 解压缩数据集


import os
import glob
import random
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch import optim
from torch.autograd import Variable
from torch.utils.data import Dataset, DataLoader
from torch import autograd

import matplotlib.pyplot as plt
import numpy as np
import logging
from tqdm import tqdm


def all_seed(seed=9999):
    """
    设置随机种子
    """
    np.random.seed(seed)  # NumPy的随机种子
    random.seed(seed)  # Python内置random模块的随机种子
    # CPU
    torch.manual_seed(seed)  # PyTorch的CPU随机种子
    # GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # PyTorch的所有GPU的随机种子
        torch.cuda.manual_seed(seed)  # PyTorch的当前GPU的随机种子
        # python 全局
    os.environ['PYTHONHASHSEED'] = str(seed)  # Python环境的hash种子
    # cudnn
    torch.backends.cudnn.deterministic = True  # 确保每次运行网络时，相同输入的输出是确定的
    torch.backends.cudnn.benchmark = False  # 不使用cudnn的自动优化，以确保结果的一致性
    torch.backends.cudnn.enabled = False  # 不使用cudnn
    print(f'Set env random_seed = {seed}')  # 打印设置的随机种子


all_seed(2001)
workspace_dir = '.'  # 设置工作目录为当前目录


class CrypkoDataset(Dataset):
    def __init__(self, fnames, transform):
        self.transform = transform  # 数据预处理函数
        self.fnames = fnames  # 数据文件名列表
        self.num_samples = len(self.fnames)  # 数据样本数量

    def __getitem__(self,idx):
        fname = self.fnames[idx]  # 获取指定索引的文件名
        img = torchvision.io.read_image(fname)  # 读取图像文件
        img = self.transform(img)  # 对图像进行预处理
        return img  # 返回处理后的图像

    def __len__(self):
        return self.num_samples  # 返回数据样本数量


def get_dataset(root):
    fnames = glob.glob(os.path.join(root, '*'))  # 获取指定目录下的所有文件名
    compose = [
        transforms.ToPILImage(),  # 将图像转换为PIL图像
        transforms.Resize((64, 64)),  # 将图像大小调整为64x64
        transforms.ToTensor(),  # 将PIL图像或者ndarray转换为tensor，并且归一化至[0-1]
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),  # 对图像进行标准化
    ]
    transform = transforms.Compose(compose)  # 将上述预处理步骤组合起来
    dataset = CrypkoDataset(fnames, transform)  # 创建数据集
    return dataset  # 返回创建的数据集


temp_dataset = get_dataset(os.path.join(workspace_dir, 'Final-GAN/GAN-data/faces'))  # 从指定目录获取数据集

images = [temp_dataset[i] for i in range(5)]  # 从数据集中获取前四张图像
grid_img = torchvision.utils.make_grid(images, nrow=5)  # 将四张图像组合成一个网格图像，每行有四张图像

plt.figure(figsize=(10,10))  # 创建一个新的图像窗口，大小为10x10
plt.imshow(grid_img.permute(1, 2, 0))  # 显示网格图像，由于PyTorch的图像通道顺序为(C,H,W)，而matplotlib的顺序为(H,W,C)，所以需要调整通道顺序
# plt.show()  # 显示图像，注释掉防止暂停运行


# 生成器
class Generator(nn.Module): #定义了一个名为Generator的生成器类，继承自PyTorch的nn.Module类。生成器的主要目的是从随机噪声中生成新的、与真实数据相似的数据。
    """
    输入形状: (batch, in_dim)
    输出形状: (batch, 3, 64, 64)
    """

    def __init__(self, in_dim, feature_dim=64):
        super(Generator, self).__init__()

        # 输入: 随机一维向量 (batch, 100(改25)) 随机生成噪点数据 -> (batch, 64 * 8 * 4 * 4)
        self.l1 = nn.Sequential(
            nn.Linear(in_dim, feature_dim * 8 * 4 * 4, bias=False),  # 线性变换
            nn.BatchNorm1d(feature_dim * 8 * 4 * 4),  # 批量归一化
            nn.ReLU()  # ReLU激活函数
        )
        # y.view(y.size(0), -1, 4, 4) -> 转成 (batch, feature_dim * 8, 4, 4)
        # 上采样并提取特征：逐步将channel中的特征信息转到 height and width 维度
        self.l2 = nn.Sequential(
            self.dconv_bn_relu(feature_dim * 8, feature_dim * 4),  # 输出 -> (batch, feature_dim * 4, 8, 8)
            self.dconv_bn_relu(feature_dim * 4, feature_dim * 2),  # 输出 -> (batch, feature_dim * 2, 16, 16)
            self.dconv_bn_relu(feature_dim * 2, feature_dim),  # 输出 -> (batch, feature_dim, 32, 32)
        )
        # 输出 -> (batch, 3, 64, 64) channel dim=1
        self.l3 = nn.Sequential(
            nn.ConvTranspose2d(feature_dim, 3, kernel_size=5, stride=2,  # 转置卷积
                               padding=2, output_padding=1, bias=False),
            nn.Tanh()  # Tanh激活函数
        )
        self.apply(weights_init)  # 应用权重初始化

    def dconv_bn_relu(self, in_dim, out_dim):
        return nn.Sequential(
            nn.ConvTranspose2d(in_dim, out_dim, kernel_size=5, stride=2,  # 转置卷积
                               padding=2, output_padding=1, bias=False),  # 双倍 height and width
            nn.BatchNorm2d(out_dim),  # 批量归一化
            nn.ReLU(True)  # ReLU激活函数
        )

    def forward(self, x):
        y = self.l1(x)  # 通过第一层
        y = y.view(y.size(0), -1, 4, 4)  # 改变形状以匹配卷积层的输入
        y = self.l2(y)  # 通过第二层
        y = self.l3(y)  # 通过第三层
        return y  # 返回生成的图像


# 判别器
class Discriminator(nn.Module): #定义了一个名为Discriminator的判别器类，继承自PyTorch的nn.Module类。判别器的主要目的是判断输入的图像是真实的还是由生成器生成的。下面是带有注释的代码：
    """
    输入: (batch, 3, 64, 64)
    输出: (batch)
    """

    def __init__(self, in_dim, feature_dim=64):
        super(Discriminator, self).__init__()

        # 输入: (batch, 3, 64, 64)
        """
        设置Discriminator的注意事项:
            在WGAN中需要移除最后一层 sigmoid
        """
        self.l1 = nn.Sequential(
            nn.Conv2d(in_dim, feature_dim, kernel_size=4, stride=2, padding=1),  # 卷积层，输出 -> (batch, 64, 32, 32)
            nn.LeakyReLU(0.2),  # LeakyReLU激活函数
            self.conv_bn_lrelu(feature_dim, feature_dim * 2),  # 卷积+批量归一化+LeakyReLU，输出 -> (batch, 128, 32, 32)
            self.conv_bn_lrelu(feature_dim * 2, feature_dim * 4),  # 卷积+批量归一化+LeakyReLU，输出 -> (batch, 256, 32, 32)
            self.conv_bn_lrelu(feature_dim * 4, feature_dim * 8),  # 卷积+批量归一化+LeakyReLU，输出 -> (batch, 512, 32, 32)
            nn.Conv2d(feature_dim * 8, 1, kernel_size=4, stride=1, padding=0),  # 卷积层，输出 -> (batch, 1, 1, 1)
            # nn.Sigmoid()  # Sigmoid激活函数
            # 在WGAN中移除了最后一层 sigmoid
        )
        self.apply(weights_init)  # 应用权重初始化

    def conv_bn_lrelu(self, in_dim, out_dim):
        """
        设置Discriminator的注意事项:
            在WGAN-GP中不能使用 nn.Batchnorm， 需要使用 nn.InstanceNorm2d 替代
        """
        return nn.Sequential(
            nn.Conv2d(in_dim, out_dim, 4, 2, 1),  # 卷积层
            nn.InstanceNorm2d(out_dim),  # 批量归一化
            # 用 nn.InstanceNorm2d 替代了 nn.BatchNorm2d
            nn.LeakyReLU(0.2),  # LeakyReLU激活函数
        )

    def forward(self, x):
        y = self.l1(x)  # 通过第一层
        y = y.view(-1)  # 改变形状以匹配全连接层的输入
        return y  # 返回判别结果


# 网络权重初始化
def weights_init(m):
    classname = m.__class__.__name__  # 获取m的类名
    if classname.find('Conv') != -1:  # 如果类名中包含'Conv'，即m是卷积层
        m.weight.data.normal_(0.0, 0.02)  # 将权重初始化为均值为0，标准差为0.02的正态分布
    elif classname.find('BatchNorm') != -1:  # 如果类名中包含'BatchNorm'，即m是批量归一化层
        m.weight.data.normal_(1.0, 0.02)  # 将权重初始化为均值为1，标准差为0.02的正态分布
        m.bias.data.fill_(0)  # 将偏置初始化为0


class TrainerGAN(): #训练生成对抗网络


    def __init__(self, config):
        self.config = config  # 配置参数

        self.G = Generator(25)  # 创建生成器
        self.D = Discriminator(3)  # 创建判别器

        self.loss = nn.BCELoss()  # 定义损失函数
        # self.gp = self.compute_gradient_penalty  #定义梯度惩罚

        """
        优化器设置注意：
            GAN: 使用 Adam optimizer
            WGAN: 使用 RMSprop optimizer
            WGAN-GP: 使用 Adam optimizer 
        """

        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=self.config["lr"], betas=(0.5, 0.999))  # 判别器的优化器
        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=self.config["lr"], betas=(0.5, 0.999))  # 生成器的优化器

        self.dataloader = None  # 数据加载器
        self.log_dir = os.path.join(self.config["workspace_dir"], 'logs')  # 日志目录
        self.ckpt_dir = os.path.join(self.config["workspace_dir"], 'checkpoints')  # 检查点目录

        # 日志格式设置
        FORMAT = '%(asctime)s - %(levelname)s: %(message)s'
        logging.basicConfig(level=logging.INFO,
                            format=FORMAT,
                            datefmt='%Y-%m-%d %H:%M')

        self.steps = 0  # 训练步数
        self.z_samples = Variable(torch.randn(25, self.config["z_dim"])).cpu()  # 随机噪声样本

    def prepare_environment(self):
        """
        训练前环境、数据与模型准备
        """
        os.makedirs(self.log_dir, exist_ok=True)  # 创建日志目录
        os.makedirs(self.ckpt_dir, exist_ok=True)  # 创建检查点目录

        # 基于时间更新日志和ckpt文件名
        time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.log_dir = os.path.join(self.log_dir, time + f'_{self.config["model_type"]}')
        self.ckpt_dir = os.path.join(self.ckpt_dir, time + f'_{self.config["model_type"]}')
        os.makedirs(self.log_dir)  # 创建日志目录
        os.makedirs(self.ckpt_dir)  # 创建检查点目录

        # 数据准备：创建dataloader
        dataset = get_dataset(os.path.join(self.config["workspace_dir"], 'Final-GAN/GAN-data/faces'))
        self.dataloader = DataLoader(dataset, batch_size=self.config["batch_size"], shuffle=True, num_workers=2)

        # 模型准备
        self.G = self.G.cpu()  # 将生成器移动到GPU
        self.D = self.D.cpu()  # 将判别器移动到GPU
        self.G.train()  # 将生成器设置为训练模式
        self.D.train()  # 将判别器设置为训练模式

    def gp(self, r_imgs, f_imgs):
        Tensor = torch.FloatTensor
        alpha = Tensor(np.random.random((r_imgs.size(0), 1, 1, 1)))
        interpolates = (alpha * r_imgs + (1 - alpha) * f_imgs).requires_grad_(True)
        d_interpolates = self.D(interpolates)
        fake = Variable(Tensor(r_imgs.shape[0]).fill_(1.0), requires_grad=False)
        gradients = autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=fake,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(1, dim=1) - 1)**2).mean()
        return gradient_penalty

    def train(self):

        """
        训练 generator 和 discriminator
        """
        self.prepare_environment()  # 准备环境

        for e, epoch in enumerate(range(self.config["n_epoch"])):  # 对每个训练周期
            progress_bar = tqdm(self.dataloader)  # 创建进度条
            progress_bar.set_description(f"Epoch {e + 1}")  # 设置进度条描述
            for i, data in enumerate(progress_bar):  # 对每个批次
                imgs = data.cpu()  # 将图像移动到GPU
                bs = imgs.size(0)  # 批次大小

                # *********************
                # *    Train D-判别器  *
                # *********************
                # 训练判别器
                z = Variable(torch.randn(bs, self.config["z_dim"])).cpu()  # 生成随机噪声
                r_imgs = Variable(imgs).cpu()  # 真实图像
                # Generator生成假照片
                f_imgs = self.G(z)  # 生成器生成假图像
                r_label = torch.ones((bs)).cpu()  # 真实标签
                f_label = torch.zeros((bs)).cpu()  # 假标签

                # Discriminator判别器前向传播
                r_logit = self.D(r_imgs)  # 判别器对真实图像的输出
                f_logit = self.D(f_imgs)  # 判别器对假图像的输出

                """
                DISCRIMINATOR损失设置注意:
                    GAN:  loss_D = (r_loss + f_loss)/2
                    WGAN: loss_D = -torch.mean(r_logit) + torch.mean(f_logit)
                    WGAN-GP:
                        gradient_penalty = self.gp(r_imgs, f_imgs)
                        loss_D = -torch.mean(r_logit) + torch.mean(f_logit) + gradient_penalty
                """
                # discriminator的损失: (评估 是否能区分真实图片和生成图片)
                #    生成fake->判别logit VS 0    &  real->判别logit VS 1

                # 判别器的损失
                # r_loss = self.loss(r_logit, r_label)  # 真实损失暂时不用
                # f_loss = self.loss(f_logit, f_label)  # 假损失暂时不用
                gradient_penalty = self.gp(r_imgs, f_imgs)

                loss_D = -torch.mean(r_logit) + torch.mean(f_logit) + gradient_penalty
                # loss_D = (r_loss + f_loss) / 2  # GAN中判别器的总损失，弃用

                # Discriminator判别器反向传播
                self.D.zero_grad()  # 清空判别器的梯度
                loss_D.backward()  # 反向传播
                self.opt_D.step()  # 更新判别器的权重

                """
                设置 WEIGHT CLIP 注意:
                    WGAN: 使用以下code
                """
                # for p in self.D.parameters():
                #     p.data.clamp_(-self.config["clip_value"], self.config["clip_value"])

                #for p in self.D.parameters():
                #    p.data.clamp_(-self.config["clip_value"], self.config["clip_value"])

                # *********************
                # *    Train G-生成器  *
                # *********************
                # 训练生成器
                if self.steps % self.config["n_critic"] == 0:
                    # 生成一些假照片
                    z = Variable(torch.randn(bs, self.config["z_dim"])).cpu()  # 生成随机噪声
                    f_imgs = self.G(z)  # 生成器生成假图像

                    # Generator前向传播
                    f_logit = self.D(f_imgs)  # 判别器对假图像的输出

                    """
                    生成器损失函数设置注意：
                        GAN: loss_G = self.loss(f_logit, r_label)
                        WGAN: loss_G = -torch.mean(self.D(f_imgs))
                        WGAN-GP: loss_G = -torch.mean(self.D(f_imgs))
                    """
                    # 生成器损失(评估 生成图片和真实 是否很接近): 生成->判别logit VS 1
                    # loss_G = self.loss(f_logit, r_label) # GAN中，弃用
                    loss_G = -torch.mean(self.D(f_imgs))

                    # Generator反向传播
                    self.G.zero_grad()  # 清空生成器的梯度
                    loss_G.backward()  # 反向传播
                    self.opt_G.step()  # 更新生成器的权重

                if self.steps % 10 == 0:
                    progress_bar.set_postfix(loss_G=loss_G.item(), loss_D=loss_D.item())  # 更新进度条
                self.steps += 1

            self.G.eval()  # 将生成器设置为评估模式
            f_imgs_sample = (self.G(self.z_samples).data + 1) / 2.0  # 生成样本图像
            filename = os.path.join(self.log_dir, f'Epoch_{epoch + 1:03d}.jpg')  # 定义文件名
            torchvision.utils.save_image(f_imgs_sample, filename, nrow=5)  # 保存图像
            logging.info(f'Save some samples to {filename}.')  # 记录日志

            # 在训练过程中显示图片
            grid_img = torchvision.utils.make_grid(f_imgs_sample.cpu(), nrow=5)  # 创建网格图像
            plt.figure(figsize=(10, 10))  # 创建图像窗口
            plt.imshow(grid_img.permute(1, 2, 0))  # 显示图像
            # plt.show()  # 显示图像，注释掉防止暂停运行

            self.G.train()  # 将生成器设置为训练模式

            if (e + 1) % 5 == 0 or e == 0:
                # 保存checkpoints.
                torch.save(self.G.state_dict(), os.path.join(self.ckpt_dir, f'G_{e}.pth'))  # 保存生成器的状态
                torch.save(self.D.state_dict(), os.path.join(self.ckpt_dir, f'D_{e}.pth'))  # 保存判别器的状态

        logging.info('Finish training')  # 记录日志

    def inference(self, G_path, n_generate=1000, n_output=30, show=False):
        """
        1. G_path： 生成器ckpt路径
        2. 可以使用此函数生成最终答案
        """

        self.G.load_state_dict(torch.load(G_path))  # 加载生成器的状态
        self.G.cpu()  # 将生成器移动到GPU
        self.G.eval()  # 将生成器设置为评估模式
        z = Variable(torch.randn(n_generate, self.config["z_dim"])).cpu()  # 生成随机噪声
        imgs = (self.G(z).data + 1) / 2.0  # 生成图像

        os.makedirs('output', exist_ok=True)  # 创建输出目录
        for i in range(n_generate):
            torchvision.utils.save_image(imgs[i], f'output/{i + 1}.jpg')  # 保存图像

        if show:
            row, col = n_output // 5 + 1, 5  # 定义行和列的数量
            grid_img = torchvision.utils.make_grid(imgs[:n_output].cpu(), nrow=row)  # 创建网格图像
            plt.figure(figsize=(row, col))  # 创建图像窗口
            plt.imshow(grid_img.permute(1, 2, 0))  # 显示图像
            # plt.show()  # 显示图像，注释掉防止暂停运行



config = {
    "model_type": "WGAN-GP",
    "batch_size": 64,
    "lr": 1e-4,
    "n_epoch": 60,
    "n_critic": 2, # 训练一次generator，多训练几次discriminator，效果更好 n_critic=5意味着训练比是1:2
    "z_dim": 25,
    # "clip_value": 1,
    "workspace_dir": workspace_dir,
    }


if __name__ == '__main__':
    trainer = TrainerGAN(config)
    trainer.train()