"""Models: a tiny depthwise-separable CNN (edge model) and bigger backbones (fallback model).
Input normalisation is baked into the network so ONNX takes plain [0,1] float images."""
import torch
import torch.nn as nn
import torchvision

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("m", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.m) / self.s


def _dsconv(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU6(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU6(inplace=True))


class TinyNet(nn.Module):
    """~10k parameters. Depthwise-separable convs, global average pooling."""
    def __init__(self, n_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, 2, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU6(inplace=True),
            _dsconv(8, 16, 2), _dsconv(16, 32, 2), _dsconv(32, 32, 1),
            _dsconv(32, 64, 2), _dsconv(64, 64, 1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))


def build_model(name, pretrained=False):
    if name == "tiny":
        net = TinyNet()
    elif name == "resnet18":
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=w)
        net.fc = nn.Linear(net.fc.in_features, 2)
    elif name == "mobilenet_v3_small":
        w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.mobilenet_v3_small(weights=w)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 2)
    else:
        raise ValueError(f"unknown model {name}")
    return nn.Sequential(Normalize(), net)


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    m = build_model(ck["model"], pretrained=False)
    m.load_state_dict(ck["state"])
    return m.eval(), ck


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(model, size=96):
    """Multiply-accumulates for one forward pass of a 1x3xSxS image (conv + linear layers)."""
    total = [0]

    def conv_hook(m, i, o):
        total[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, i, o):
        total[0] += m.in_features * m.out_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return total[0]
