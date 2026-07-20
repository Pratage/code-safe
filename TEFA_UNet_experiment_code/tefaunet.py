# -*- coding: utf-8 -*-
import numpy as np

from torch import nn
from torch.nn import functional as F
import torch
from torchvision import models
import torchvision
from lga_block import LGANode
from msr_block import MultiScaleFeatureFusion


class VGGBlock(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels, act_func=nn.ReLU(inplace=True)):
        super(VGGBlock, self).__init__()
        self.act_func = act_func
        self.conv1 = nn.Conv2d(in_channels, middle_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(middle_channels)
        self.conv2 = nn.Conv2d(middle_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act_func(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act_func(out)

        return out

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResBlock, self).__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels))
        self.double_conv = DoubleConv(in_channels, out_channels)
        self.down_sample = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = self.downsample(x)
        out = self.double_conv(x)
        out = self.relu(out + identity)
        return self.down_sample(out),out

class NestedUnet(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        num_class = 3
        num_channels = int(getattr(args, "input_channels", 4))
        base_channels = int(getattr(args, "base_channels", 32))
        bottleneck_channels = int(
            getattr(args, "bottleneck_channels", 0) or base_channels * 16
        )
        nb_filter = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            bottleneck_channels,
        ]

        """
        Basebone
        """
        #resnet = models.resnet34(pretrained=False)
        self.conv0_0 = VGGBlock(num_channels, nb_filter[0], nb_filter[0])
        self.smfa0_0 = LGANode(nb_filter[0], nb_filter[0])
        self.conv1_0 = VGGBlock(nb_filter[0], nb_filter[1], nb_filter[1])
        self.smfa1_0 = LGANode(nb_filter[1], nb_filter[1])
        self.conv2_0 = VGGBlock(nb_filter[1], nb_filter[2], nb_filter[2])
        self.smfa2_0 = LGANode(nb_filter[2], nb_filter[2])
        self.conv3_0 = VGGBlock(nb_filter[2], nb_filter[3], nb_filter[3])
        self.smfa3_0 = LGANode(nb_filter[3], nb_filter[3])
        self.conv4_0 = VGGBlock(nb_filter[3], nb_filter[4], nb_filter[4])
        self.smfa4_0 = LGANode(nb_filter[4], nb_filter[4])
        #self.firstconv = nn.Conv2d(num_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        #self.firstbn = nn.BatchNorm2d(32)
        #self.firstrelu = resnet.relu
        #self.firstmaxpool = resnet.maxpool

        #self.encoder1 = resnet.layer1
        #self.encoder2 = resnet.layer2
        #self.encoder3 = resnet.layer3
        #self.encoder4 = resnet.layer4

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        #self.conv0_0 = VGGBlock(args.input_channels, nb_filter[0], nb_filter[0])
        #self.conv1_0 = VGGBlock(nb_filter[0], nb_filter[1], nb_filter[1])
        #self.conv2_0 = VGGBlock(nb_filter[1], nb_filter[2], nb_filter[2])
        #self.conv3_0 = VGGBlock(nb_filter[2], nb_filter[3], nb_filter[3])
        #self.conv4_0 = VGGBlock(nb_filter[3], nb_filter[4], nb_filter[4])

        self.conv0_1 = VGGBlock(nb_filter[0]+nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_1 = VGGBlock(nb_filter[1]+nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_1 = VGGBlock(nb_filter[2]+nb_filter[3], nb_filter[2], nb_filter[2])
        self.conv3_1 = VGGBlock(nb_filter[3]+nb_filter[4], nb_filter[3], nb_filter[3])

        self.conv0_2 = VGGBlock(nb_filter[0]*2+nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_2 = VGGBlock(nb_filter[1]*2+nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_2 = VGGBlock(nb_filter[2]*2+nb_filter[3], nb_filter[2], nb_filter[2])

        self.msff0_3 = MultiScaleFeatureFusion(dim=nb_filter[0], scales=(1, 3, 5), reduction_ratio=4)
        self.conv0_3 = VGGBlock(nb_filter[0]*3+nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_3 = VGGBlock(nb_filter[1]*3+nb_filter[2], nb_filter[1], nb_filter[1])

        self.msff0_4 = MultiScaleFeatureFusion(dim=nb_filter[0], scales=(1, 3, 5), reduction_ratio=4)
        self.conv0_4 = VGGBlock(nb_filter[0]*4+nb_filter[1], nb_filter[0], nb_filter[0])

        if self.args.deepsupervision:
            self.final1 = nn.Conv2d(nb_filter[0], 3, kernel_size=1)
            self.final2 = nn.Conv2d(nb_filter[0], 3, kernel_size=1)
            self.final3 = nn.Conv2d(nb_filter[0], 3, kernel_size=1)
            self.final4 = nn.Conv2d(nb_filter[0], 3, kernel_size=1)
        else:
            self.final = nn.Conv2d(nb_filter[0], 3, kernel_size=1)


    def forward(self, x):
        x0_0 = self.conv0_0(x)
        x0_0 = self.smfa0_0(x0_0) #+ x0_0

        x1_0 = self.conv1_0(self.pool(x0_0))
        x1_0 = self.smfa1_0(x1_0)

        x2_0 = self.conv2_0(self.pool(x1_0))
        x2_0 = self.smfa2_0(x2_0) #+ x2_0

        x3_0 = self.conv3_0(self.pool(x2_0))
        x3_0 = self.smfa3_0(x3_0)

        x4_0 = self.conv4_0(self.pool(x3_0))
        x4_0 = self.smfa4_0(x4_0)

        #print (x0_0.shape)32, 160, 160
        #print (x1_0.shape)64, 80, 80
        #print (x2_0.shape)128, 40, 40
        #print (x3_0.shape)256, 20, 20
        #print (x4_0.shape)512, 10, 10

        #input = self.firstconv(input)
        #input = self.firstbn(input)
        #input = F.relu(input)
        # Encoder
        #x = self.firstmaxpool(input)  # 32
        #print(x.shape)
        #e1 = self.encoder1(x)  # 64
        #e2 = self.encoder2(e1)  # 128
        #e3 = self.encoder3(e2)  # 256
        #e4 = self.encoder4(e3)  # 512


        #Decoder
        #x0_0 = input # 64, 160, 160
        #print(x0_0.shape)
        #x1_0 = e1 # 64, 80, 80
        #print(x1_0.shape)
        #out = torch.cat([x0_0, self.up(x1_0)], 1) # 128, 160, 160
        #print(out.shape)
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))

        #x2_0 = e2
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))

        #x3_0 = e3
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))
        x0_3 = self.msff0_3(x0_3)

        #x4_0 = e4
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))
        x0_4 = self.msff0_4(x0_4)

        if self.args.deepsupervision:
            output1 = self.final1(x0_1)
            output2 = self.final2(x0_2)
            output3 = self.final3(x0_3)
            output4 = self.final4(x0_4)
            return [output1, output2, output3, output4]

        else:
            output = self.final(x0_4)
            return output


class TransUNetConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(TransUNetConvBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TransUNetUpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super(TransUNetUpBlock, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = TransUNetConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)
        return self.conv(torch.cat([x, skip], dim=1))


class TransUNet(nn.Module):
    def __init__(self, args):
        super(TransUNet, self).__init__()
        in_channels = int(getattr(args, "input_channels", 4))
        num_classes = 3
        base_channels = int(getattr(args, "transunet_base_channels", 16))
        embed_dim = int(getattr(args, "transunet_embed_dim", 0) or base_channels * 8)
        num_heads = int(getattr(args, "transunet_heads", 8))
        num_layers = int(getattr(args, "transunet_layers", 4))
        dropout = float(getattr(args, "transunet_dropout", 0.1))
        if embed_dim % num_heads != 0:
            raise ValueError("transunet_embed_dim must be divisible by transunet_heads")

        self.enc1 = TransUNetConvBlock(in_channels, base_channels)
        self.enc2 = TransUNetConvBlock(base_channels, base_channels * 2)
        self.enc3 = TransUNetConvBlock(base_channels * 2, base_channels * 4)
        self.bottleneck = TransUNetConvBlock(base_channels * 4, embed_dim)
        self.pool = nn.MaxPool2d(2, 2)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_embed = nn.Parameter(torch.zeros(1, 20 * 20, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.dec3 = TransUNetUpBlock(embed_dim, base_channels * 4, base_channels * 4)
        self.dec2 = TransUNetUpBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.dec1 = TransUNetUpBlock(base_channels * 2, base_channels, base_channels)
        self.final = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.bottleneck(self.pool(x3))

        b, c, h, w = x4.shape
        tokens = x4.flatten(2).transpose(1, 2)
        pos_embed = self.pos_embed
        if tokens.shape[1] != pos_embed.shape[1]:
            pos_embed = F.interpolate(
                pos_embed.transpose(1, 2).reshape(1, c, 20, 20),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            ).flatten(2).transpose(1, 2)
        tokens = self.transformer(tokens + pos_embed)
        x4 = tokens.transpose(1, 2).reshape(b, c, h, w)

        x = self.dec3(x4, x3)
        x = self.dec2(x, x2)
        x = self.dec1(x, x1)
        return self.final(x)
