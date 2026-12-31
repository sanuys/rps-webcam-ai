"""Two small CNNs, both trained from random weights (no pretrained files are loaded).

HandDetector : whole camera frame (192x192) -> where are the hands?
GestureNet   : one cropped hand (96x96)     -> 20 fine gestures -> rock / paper / scissors / none
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DET_SIZE = 192
DET_STRIDE = 8
CLS_SIZE = 96
CLASSES = ["rock", "paper", "scissors", "none"]

# The network learns these fine gestures; their probabilities are summed into the 4 answers.
FINE = ["fist", "palm", "stop", "stop_inverted", "four", "peace", "peace_inverted", "two_up", "two_up_inverted",
        "rock", "call", "dislike", "like", "mute", "ok", "one", "three", "three2", "no_gesture", "background"]
FINE_TO_ANSWER = [0, 1, 1, 1, 1, 2, 2, 2, 2] + [3] * 11


def conv_bn(c_in, c_out, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, stride, k // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(inplace=True),
    )


class SqueezeExcite(nn.Module):
    """Lets the network turn whole channels up or down from global context."""

    def __init__(self, c, r=8):
        super().__init__()
        self.fc1 = nn.Conv2d(c, max(8, c // r), 1)
        self.fc2 = nn.Conv2d(max(8, c // r), c, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(s))))


class ResBlock(nn.Module):
    """Residual block: output = shortcut(x) + F(x), so gradients reach early layers."""

    def __init__(self, c_in, c_out, stride=1, se=False, drop_path=0.0):
        super().__init__()
        self.conv1 = conv_bn(c_in, c_out, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out)
        )
        self.se = SqueezeExcite(c_out) if se else nn.Identity()
        self.drop_path = drop_path
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2) if stride == 2 else nn.Identity(),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        y = self.se(self.conv2(self.conv1(x)))
        if self.training and self.drop_path > 0:
            keep = 1 - self.drop_path
            y = y * torch.bernoulli(y.new_full((y.shape[0], 1, 1, 1), keep)) / keep
        return F.silu(self.shortcut(x) + y)


def init_weights(model):
    """He initialisation (keeps signal size steady from layer to layer).

    Squeeze-Excite gates start open (sigmoid(2) = 0.88).  Random half-closed gates together with
    zero-initialised residual branches made this small network learn several times slower.
    """
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    for m in model.modules():
        if isinstance(m, SqueezeExcite):
            nn.init.zeros_(m.fc2.weight)
            nn.init.constant_(m.fc2.bias, 2.0)


class HandDetector(nn.Module):
    """CenterNet-style, anchor-free detector.

    Output (B, 5, 24, 24): hand-centre heatmap logit, centre offset x/y (cells),
    log box width/height (in units of the 8 px stride).
    """

    def __init__(self, w=(16, 24, 48, 96, 144), neck=64):
        super().__init__()
        self.stem = conv_bn(3, w[0], 3, 2)
        self.s4 = nn.Sequential(ResBlock(w[0], w[1], 2), ResBlock(w[1], w[1]))
        self.s8 = nn.Sequential(ResBlock(w[1], w[2], 2), ResBlock(w[2], w[2]))
        self.s16 = nn.Sequential(ResBlock(w[2], w[3], 2), ResBlock(w[3], w[3]))
        self.s32 = nn.Sequential(ResBlock(w[3], w[4], 2), ResBlock(w[4], w[4]))
        self.l8, self.l16, self.l32 = (nn.Conv2d(c, neck, 1) for c in w[2:])
        self.f16 = conv_bn(neck, neck)
        self.f8 = conv_bn(neck, neck)
        self.head = nn.Sequential(conv_bn(neck, neck), nn.Conv2d(neck, 5, 1))
        init_weights(self)
        nn.init.normal_(self.head[1].weight, std=0.01)
        nn.init.constant_(self.head[1].bias[0:1], -4.0)  # almost every cell is background

    def forward(self, x):
        c8 = self.s8(self.s4(self.stem(x)))
        c16 = self.s16(c8)
        c32 = self.s32(c16)
        p16 = self.f16(self.l16(c16) + F.interpolate(self.l32(c32), scale_factor=2.0, mode="nearest"))
        p8 = self.f8(self.l8(c8) + F.interpolate(p16, scale_factor=2.0, mode="nearest"))
        return self.head(p8)


class GestureNet(nn.Module):
    """ResNet-style classifier with Squeeze-and-Excitation."""

    def __init__(self, w=(32, 48, 96, 192, 288), num_classes=len(FINE), dropout=0.2, drop_path=0.1):
        super().__init__()
        self.stem = conv_bn(3, w[0], 3, 2)
        blocks, c = [], w[0]
        n = 2 * (len(w) - 1)
        for i, c_out in enumerate(w[1:]):
            blocks.append(ResBlock(c, c_out, 2, True, drop_path * (2 * i) / n))
            blocks.append(ResBlock(c_out, c_out, 1, True, drop_path * (2 * i + 1) / n))
            c = c_out
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c, num_classes)
        init_weights(self)

    def forward(self, x):
        return self.fc(self.drop(self.blocks(self.stem(x)).mean((2, 3))))


def answer_probs(fine_logits):
    """20 fine gestures -> probabilities of rock / paper / scissors / none."""
    p = fine_logits.softmax(1)
    return p.new_zeros(len(p), 4).index_add_(1, torch.tensor(FINE_TO_ANSWER), p)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    import time

    for name, net, size in (("HandDetector", HandDetector(), DET_SIZE), ("GestureNet", GestureNet(), CLS_SIZE)):
        x = torch.randn(32, 3, size, size)
        print(name, "params", f"{count_params(net):,}", "out", tuple(net(x).shape))
        net.train()
        net(x).square().mean().backward()
        t = time.time()
        for _ in range(4):
            net(x).square().mean().backward()
        print("  train speed %.0f img/s" % (4 * 32 / (time.time() - t)))
