"""EC-Net inference with official model-200 weights and PyTorch point ops.

Generator specification: github.com/yulequan/EC-Net, d20ad3fa3f3bc078e5fa07645e3b5a51a1d5e29a.
Export the official TensorFlow checkpoint to .npz with this module's CLI.
The export only requires tensorflow-checkpoint-reader==0.2.2.
"""

import numpy as np
import torch

from models.pointnet_util import index_points
from pie_boundary import farthest_indices


class EcBoundary:
    def __init__(self, weights, device):
        with np.load(weights) as state:
            self.weights = {name: torch.from_numpy(state[name]).to(device) for name in state.files}

    def linear(self, x, name, relu=True):
        prefix = f'generator/{name}'
        weight = self.weights[f'{prefix}/conv2d/kernel'].squeeze(0).squeeze(0)
        x = x @ weight + self.weights[f'{prefix}/conv2d/bias']
        return x.relu() if relu else x

    @torch.inference_mode()
    def __call__(self, context):
        # Keep the released model's 1024 inputs and first-half crop.
        xyz = context[:, :1024]
        xyz = xyz - xyz.mean(dim=1, keepdim=True)
        xyz = xyz / xyz.norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp_min(1e-8)
        cropped = xyz[:, :512]
        source, result = xyz, None
        skip = []
        for level, (count, radius, neighbors) in enumerate(zip(
                (1024, 512, 256, 128), (0.1, 0.2, 0.4, 0.6), (12, 32, 32, 32)), 1):
            # At level one every source point is used. Preserve the source
            # order so its features align directly with the cropped inputs.
            positions = source if level == 1 else index_points(source, farthest_indices(source, count))
            distances = torch.cdist(positions, source, compute_mode='donot_use_mm_for_euclid_dist')
            order = torch.arange(source.shape[1], device=xyz.device).expand_as(distances)
            neighbors_idx = order.masked_fill(distances >= radius, source.shape[1]).topk(
                neighbors, largest=False, sorted=True).values
            neighbors_idx = torch.where(neighbors_idx < source.shape[1], neighbors_idx, neighbors_idx[:, :, :1])
            local = index_points(source, neighbors_idx) - positions[:, :, None, :]
            if result is not None:
                local = torch.cat((local, index_points(result, neighbors_idx)), dim=-1)
            for i in range(3):
                local = self.linear(local, f'layer{level}/conv{i}')
            result = local.amax(dim=2)
            source = positions
            if level == 1:
                skip.append(result[:, :512])
            else:
                near, indices = torch.cdist(cropped, source, compute_mode='donot_use_mm_for_euclid_dist').topk(3, largest=False)
                weights = near.square().clamp_min(1e-10).reciprocal()
                weights /= weights.sum(dim=-1, keepdim=True)
                interp = (index_points(result, indices) * weights[..., None]).sum(dim=2)
                skip.append(self.linear(interp, f'fa_layer{5-level}/conv_0'))
        features = torch.cat(list(reversed(skip)), dim=-1)
        up = torch.cat([self.linear(self.linear(features, f'up_layer/conv1_{i}'), f'up_layer/conv2_{i}')
                        for i in range(4)], dim=1)
        edge_features = self.linear(up, 'dist_fc1')
        edge_distance = self.linear(edge_features, 'dist_fc2', relu=False).squeeze(-1)
        offsets = self.linear(self.linear(torch.cat((up, edge_features), dim=-1), 'coord_fc1'),
                              'coord_fc2', relu=False)
        generated = cropped.repeat(1, 4, 1) + offsets
        # Convert generated edge candidates to scores on the original inputs.
        # Use the 96 closest-to-edge generated candidates as in the official evaluator.
        distance, indices = edge_distance.topk(96, largest=False)
        generated = index_points(generated, indices)
        match_distance, source_idx = torch.cdist(generated, xyz).min(dim=-1)
        scores = torch.full_like(xyz[:, :, 0], -torch.inf)
        scores.scatter_reduce_(1, source_idx, -(distance.clamp(0, 0.5) + match_distance),
                               reduce='amax', include_self=True)
        return scores[:, :500]


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', help='TensorFlow checkpoint prefix, e.g. model-200')
    parser.add_argument('output', help='output .npz path')
    args = parser.parse_args()
    # The standalone reader still imports NumPy's pre-2.0 type aliases.
    if not hasattr(np, 'string_'):
        np.string_ = np.bytes_
        np.unicode_ = np.str_
    from tensorflow_checkpoint_reader.py_checkpoint_reader import NewCheckpointReader

    checkpoint = NewCheckpointReader(args.checkpoint)
    weights = {key: checkpoint.get_tensor(key) for key in checkpoint.get_variable_to_shape_map()
               if key.startswith('generator/') and key.endswith(('/kernel', '/bias'))}
    if len(weights) != 54 or not all(np.isfinite(w).all() for w in weights.values()):
        raise ValueError('Expected the 54 finite generator tensors from model-200')
    np.savez(args.output, **weights)
