"""Small obstacle-distance network for the AI deck GAP8 (layers chosen to convert well with
GreenWaves NNTool: conv + batchnorm + ReLU, max-pool, global average pool, linear; 8-bit friendly).
Input: 1 x 122 x 162 greyscale (half camera resolution), values 0..1.
Output: log(distance in metres) of the obstacle straight ahead."""
import torch
import torch.nn as nn


def block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DistNet(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),   # 61 x 81
            nn.MaxPool2d(2),                                                                  # 30 x 40
            block(w, w, 1), block(w, 2 * w, 2),                                               # 15 x 20
            block(2 * w, 2 * w, 1), block(2 * w, 4 * w, 2),                                   # 8 x 10
            block(4 * w, 4 * w, 1),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(4 * w, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def macs(model, shape=(1, 1, 122, 162)):
    total = [0]
    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            total[0] += o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            total[0] += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval(); model(torch.zeros(shape)); [h.remove() for h in hs]
    return total[0]
