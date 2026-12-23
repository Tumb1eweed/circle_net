"""PyTorch adaptation of the official PIE-NET stage-1 edge detector.

Based on models/model.py and utils/pointnet_util.py at upstream commit
06690faa877af93bd851f39e7e6ef34a50a75de2 (Apache-2.0). Channel widths,
ball radii, 32-neighbor groups, and feature propagation widths follow
upstream. Sampling counts are halved at each level for 2,000-point inputs.
Only the binary edge head is trained here. See github.com/wangxiaogang866/PIE-NET.
"""

import torch
from torch import nn
from torch.nn import functional as F

from models.pointnet_util import index_points


def mlp(channels):
    return nn.Sequential(*(layer for a, b in zip(channels, channels[1:])
                           for layer in (nn.Conv1d(a, b, 1), nn.BatchNorm1d(b), nn.ReLU())))


@torch.no_grad()
def farthest_indices(xyz, count):
    batch, points, _ = xyz.shape
    rows = torch.arange(batch, device=xyz.device)
    selected = torch.empty(batch, count, dtype=torch.long, device=xyz.device)
    nearest = xyz.new_full((batch, points), float('inf'))
    index = torch.zeros(batch, dtype=torch.long, device=xyz.device)
    for i in range(count):
        selected[:, i] = index
        distance = (xyz - xyz[rows, index, None]).square().sum(-1)
        nearest = torch.minimum(nearest, distance)
        index = nearest.argmax(dim=1)
    return selected


@torch.no_grad()
def geometry(context):
    xyz = context - context.mean(dim=1, keepdim=True)
    xyz = xyz / xyz.norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp_min(1e-8)
    pyramid = [xyz]
    for radius in (0.05, 0.1, 0.2, 0.4):
        count = xyz.shape[1] // 2
        centroids = index_points(xyz, farthest_indices(xyz, count))
        distances = torch.cdist(centroids, xyz, compute_mode='donot_use_mm_for_euclid_dist')
        order = torch.arange(xyz.shape[1], device=xyz.device).expand_as(distances)
        candidates = order.masked_fill(distances >= radius, xyz.shape[1])
        group = candidates.topk(32, largest=False, sorted=True).values
        group = torch.where(group < xyz.shape[1], group, group[:, :, :1])
        relative = index_points(xyz, group) - centroids[:, :, None, :]
        near, interpolation = distances.transpose(1, 2).topk(3, largest=False)
        weights = near.square().clamp_min(1e-10).reciprocal()
        weights = weights / weights.sum(dim=-1, keepdim=True)
        pyramid.extend((group, relative, interpolation, weights))
        xyz = centroids
    return pyramid


class PieBoundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.abstraction = nn.ModuleList(mlp(channels) for channels in (
            [3, 32, 32, 64], [67, 64, 64, 128], [131, 128, 128, 256], [259, 256, 256, 512]))
        self.propagation = nn.ModuleList(mlp(channels) for channels in (
            [768, 256, 256], [384, 256, 256], [320, 256, 128], [128, 128, 128, 128]))
        self.features = mlp([128, 128])
        self.edge_features = mlp([128, 128])
        self.edge_classifier = nn.Sequential(nn.Conv1d(128, 128, 1), nn.Conv1d(128, 2, 1))

    def forward(self, pyramid):
        features = [None]
        for i, layer in enumerate(self.abstraction):
            group, relative = pyramid[1 + 4*i:3 + 4*i]
            local = relative if features[-1] is None else torch.cat((relative, index_points(features[-1], group)), dim=-1)
            batch, points, neighbors, channels = local.shape
            encoded = layer(local.flatten(1, 2).transpose(1, 2))
            features.append(encoded.transpose(1, 2).reshape(batch, points, neighbors, -1).amax(dim=2))
        dense = features[-1]
        for i, layer in zip(reversed(range(4)), self.propagation):
            indices, weights = pyramid[3 + 4*i:5 + 4*i]
            dense = (index_points(dense, indices) * weights[..., None]).sum(dim=2)
            if features[i] is not None:
                dense = torch.cat((dense, features[i]), dim=-1)
            dense = layer(dense.transpose(1, 2)).transpose(1, 2)
        features = F.dropout(self.features(dense.transpose(1, 2)), p=0.5, training=self.training)
        return self.edge_classifier(self.edge_features(features)).transpose(1, 2)
