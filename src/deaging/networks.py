import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class SPADE(nn.Module):
    def __init__(self, norm_nc, label_nc):
        super().__init__()
        self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False)

        nhidden = 128
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
        )
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)

    def forward(self, x, segmap):
        segmap = F.interpolate(segmap, size=x.size()[2:], mode="nearest")
        normalized = self.param_free_norm(x)
        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)
        return normalized * (1 + gamma) + beta


class SPADEResnetBlock(nn.Module):
    def __init__(self, fin, fout, semantic_nc):
        super().__init__()
        self.learned_shortcut = fin != fout
        fmiddle = min(fin, fout)

        self.conv_0 = spectral_norm(nn.Conv2d(fin, fmiddle, kernel_size=3, padding=1))
        self.conv_1 = spectral_norm(nn.Conv2d(fmiddle, fout, kernel_size=3, padding=1))
        if self.learned_shortcut:
            self.conv_s = spectral_norm(nn.Conv2d(fin, fout, kernel_size=1, bias=False))

        self.spade_0 = SPADE(fin, semantic_nc)
        self.spade_1 = SPADE(fmiddle, semantic_nc)
        if self.learned_shortcut:
            self.spade_s = SPADE(fin, semantic_nc)

        self.actvn = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, x, seg):
        if self.learned_shortcut:
            x_s = self.spade_s(x, seg)
            x_s = self.conv_s(self.actvn(x_s))
        else:
            x_s = x

        dx = self.spade_0(x, seg)
        dx = self.actvn(dx)
        dx = self.conv_0(dx)
        dx = self.spade_1(dx, seg)
        dx = self.actvn(dx)
        dx = self.conv_1(dx)

        return x_s + dx


class SPADEGenerator(nn.Module):
    """
    256x256 기준 SPADE Generator.
    Encoder: 256 -> 128 -> 64 -> 32 -> 16 (4단계 다운샘플)
    Decoder: 16 -> 32 -> 64 -> 128 -> 256 (4단계 업샘플)
    """

    def __init__(self, input_nc=3, label_nc=4, z_dim=256):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(input_nc, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(512, 512, 3, stride=1, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Flatten(),
            nn.Linear(16 * 16 * 512, z_dim),
        )

        self.fc = nn.Linear(z_dim, 16 * 16 * 1024)

        self.head_0 = SPADEResnetBlock(1024, 1024, label_nc)
        self.G_middle_0 = SPADEResnetBlock(1024, 1024, label_nc)
        self.G_middle_1 = SPADEResnetBlock(1024, 1024, label_nc)
        self.up_0 = SPADEResnetBlock(1024, 512, label_nc)
        self.up_1 = SPADEResnetBlock(512, 256, label_nc)
        self.up_2 = SPADEResnetBlock(256, 128, label_nc)
        self.up_3 = SPADEResnetBlock(128, 64, label_nc)

        self.conv_img = nn.Conv2d(64, 3, kernel_size=3, padding=1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, img, segmap):
        z = self.encoder(img)

        x = self.fc(z)
        x = x.view(-1, 1024, 16, 16)

        x = self.head_0(x, segmap)
        x = self.up(x)

        x = self.G_middle_0(x, segmap)
        x = self.up(x)

        x = self.G_middle_1(x, segmap)
        x = self.up(x)

        x = self.up_0(x, segmap)
        x = self.up(x)

        x = self.up_1(x, segmap)
        x = self.up_2(x, segmap)
        x = self.up_3(x, segmap)

        x = F.leaky_relu(x, 2e-1, inplace=False)
        x = self.conv_img(x)
        x = torch.tanh(x)

        return x, z
