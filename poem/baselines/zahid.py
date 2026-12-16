"""ZAHID2023_PAPER_ADAPTED: self-operational CNN reimplemented from the paper.

Paper: Global ECG Classification by Self-Operational Neural Networks With Feature
Injection, TBME 2023, DOI 10.1109/TBME.2022.3187874. The authors' repository is
public but carries no license file, so this module is an independent implementation
of the published polynomial-convolution mathematics. No author source is copied and
FastONN is neither vendored nor imported.
"""

import math

import torch
from torch import nn

NAME = "ZAHID2023_PAPER_ADAPTED"
LICENSE = "NO_LICENSE_FILE_INDEPENDENT_PAPER_REIMPLEMENTATION"
UPSTREAM = "https://github.com/MUzairZahid/Global-ECG-Classification@f552d4caef215f974d1265254dc7e7c4afc2aa1c"


class SelfONN1d(nn.Module):
    """y = Conv(cat(x, x^2, ..., x^Q), W) with zero padding and no bias-free shortcut."""

    def __init__(self, cin, cout, k=3, q=3):
        super().__init__()
        self.q = q
        self.k = k
        self.weight = nn.Parameter(torch.empty(cout, q * cin, k))
        self.bias = nn.Parameter(torch.empty(cout))

    def forward(self, x):
        feats = [x]
        for _ in range(self.q - 1):
            feats.append(feats[-1] * x)
        return torch.nn.functional.conv1d(torch.cat(feats, 1), self.weight, self.bias)


class Zahid(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.op1 = SelfONN1d(9, 32)
        self.encoder.bn1 = nn.BatchNorm1d(32, eps=1e-5, momentum=0.1)
        self.encoder.op2 = SelfONN1d(32, 64)
        self.encoder.bn2 = nn.BatchNorm1d(64, eps=1e-5, momentum=0.1)
        self.head = nn.Module()
        self.head.fc1 = nn.Linear(68, 32)
        self.head.fc2 = nn.Linear(32, 3)

    def forward(self, cwt, rr):
        x = torch.tanh(self.encoder.bn1(self.encoder.op1(cwt)))
        x = nn.functional.max_pool1d(x, 7, 7)
        x = torch.tanh(self.encoder.bn2(self.encoder.op2(x)))
        x = nn.functional.adaptive_max_pool1d(x, 1).flatten(1)
        return self.head.fc2(torch.relu(self.head.fc1(torch.cat((x, rr), 1))))


def initialize(model, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in (model.encoder.op1, model.encoder.op2, model.head.fc1, model.head.fc2):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5), generator=g)
            fan = nn.init._calculate_correct_fan(m.weight, "fan_in")
            bound = 1 / math.sqrt(fan)
            m.bias.uniform_(-bound, bound, generator=g)
        for b in (model.encoder.bn1, model.encoder.bn2):
            b.weight.fill_(1.0)
            b.bias.zero_()
            b.running_mean.zero_()
            b.running_var.fill_(1.0)
            b.num_batches_tracked.zero_()
    return model


def source_optimizer(model):
    return torch.optim.Adam(
        model.parameters(), lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0
    )


def source_lr(epoch):
    if not 1 <= epoch <= 35:
        raise ValueError("ZAHID_SOURCE_EPOCH_RANGE")
    if epoch <= 10:
        return 0.01
    if epoch <= 20:
        return 0.001
    if epoch <= 30:
        return 0.0001
    return 0.00001


def transfer_optimizer(model, encoder_lr, head_lr):
    return torch.optim.AdamW(
        [
            dict(
                params=list(model.encoder.parameters()),
                lr=encoder_lr,
                group="encoder",
                weight_decay=0.0,
            ),
            dict(
                params=list(model.head.parameters()),
                lr=head_lr,
                group="head",
                weight_decay=0.0,
            ),
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
    )


def ce_loss(model, logits, y):
    loss = nn.functional.cross_entropy(logits, y)
    return loss, dict(ce=float(loss.detach()))


def encoder_modules(model):
    return [model.encoder]


def head_modules(model):
    return [model.head]


def encode(model, batch):
    cwt, rr = batch
    x = torch.tanh(model.encoder.bn1(model.encoder.op1(cwt)))
    x = nn.functional.max_pool1d(x, 7, 7)
    x = torch.tanh(model.encoder.bn2(model.encoder.op2(x)))
    return nn.functional.adaptive_max_pool1d(x, 1).flatten(1), rr


def decode(model, emb, batch):
    x, rr = emb
    return model.head.fc2(torch.relu(model.head.fc1(torch.cat((x, rr), 1))))


def forward(model, batch):
    return decode(model, encode(model, batch), batch)
