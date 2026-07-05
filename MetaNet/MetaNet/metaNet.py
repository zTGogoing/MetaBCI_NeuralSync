from collections import OrderedDict
import torch
import torch.nn as nn
from torch import Tensor
from .base import SkorchNet4


class Square(nn.Module):
    def __init__(self):
        super(Square, self).__init__()

    def forward(self, X):
        return torch.square(X)


class SafeLog(nn.Module):
    def __init__(self, eps=1e-6):
        super(SafeLog, self).__init__()
        self.eps = eps

    def forward(self, X):
        return torch.log(torch.clamp(X, min=self.eps))
class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result = self.maxpool(x)
        avg_result = self.avgpool(x)
        max_out = self.se(max_result)
        avg_out = self.se(avg_result)
        att = self.sigmoid(max_out + avg_out)
        return att*x+x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result, _ = torch.max(x, dim=1, keepdim=True)
        avg_result = torch.mean(x, dim=1, keepdim=True)
        result = torch.cat([max_result, avg_result], 1)
        output = self.conv(result)
        att = self.sigmoid(output)
        return att*x+x


class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class Flatten(nn.Module):
    def forward(self, x):
        return x.reshape(x.shape[0], -1)





@SkorchNet4
class MetaNet(nn.Module):
    def __init__(self,n_channels: int, n_samples: int, n_classes: int, f1=16, kernel_size=64, D=2, pooling_size1=8, pooling_size2=8, dropout_rate=0.5):
        super().__init__()
        f2 = D * f1
        self.cnn_module = nn.Sequential(
        OrderedDict( [
            # temporal conv
            ("time_conv",nn.Conv2d(1, f1, (1, kernel_size), (1, 1), padding='same', bias=False)),  # [batch, 22, 250]
            ("bn1", nn.BatchNorm2d(f1)) ,
            # channel depth-wise conv
            ("channel_conv",nn.Conv2d(f1, f2, (n_channels, 1), (1, 1), groups=f1, padding='valid', bias=False)) , #
            ("bn2", nn.BatchNorm2d(f2)),
            ("elu1", nn.ELU()),
            ("avg_pool1",nn.AvgPool2d((1, pooling_size1))),
            ("drop1", nn.Dropout(dropout_rate)),
            # spatial conv
            ("space_conv", nn.Conv2d(f2, f2, (1, 16), padding='same', bias=False)),
            ("bn3",nn.BatchNorm2d(f2)),
            ("elu2",nn.ELU()),
            # average pooling 2 to adjust the length of feature into transformer encoder
            ("avg_pool2",nn.AvgPool2d((1, pooling_size2))),
            ("drop2", nn.Dropout(dropout_rate)),
        ]))
        self.ca_module=nn.Sequential(OrderedDict( [
            ("channel_att",ChannelAttention(32)),
            ("flatten", Flatten()) ]))
        # self.fc = nn.Linear(480, n_channels)
        with torch.no_grad():
            fake_input = torch.zeros((1, 1, n_channels, n_samples))
            fake_output = self.ca_module(self.cnn_module(fake_input))
            middle_size = fake_output.shape[-1]

        self.fc_layer = nn.Linear(middle_size, n_classes, bias=True)
        self.model = nn.Sequential(self.cnn_module, self.ca_module, self.fc_layer)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.cnn_module.time_conv.weight, gain=1)
        nn.init.xavier_uniform_(self.cnn_module.channel_conv.weight, gain=1)
        nn.init.xavier_uniform_(self.cnn_module.space_conv.weight, gain=1)
        for bn in [self.cnn_module.bn1, self.cnn_module.bn2, self.cnn_module.bn3]:
            nn.init.constant_(bn.weight, 1)
            nn.init.constant_(bn.bias, 0)
        att = self.ca_module.channel_att
        nn.init.xavier_uniform_(att.se[0].weight, gain=1)
        nn.init.xavier_uniform_(att.se[2].weight, gain=1)
        nn.init.xavier_uniform_(self.fc_layer.weight, gain=1)
        nn.init.constant_(self.fc_layer.bias, 0)

    def forward(self, x):
        # Input shape: [batch, channel, time]
        x = x.unsqueeze(1)
        x = self.cnn_module(x)
        x=self.ca_module(x)
        out = self.fc_layer(x)
        return out
    
