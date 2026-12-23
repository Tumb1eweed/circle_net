"""Controlled extensions of the serialized point attention network."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from model_point_attention import CircleNetPointAttention
from repro_model import weighted_circle_fit


class CircleNetExperiment(CircleNetPointAttention):
    def __init__(self, *, decouple=False, gated=False, refine=False):
        super().__init__()
        self.fit_fusion = nn.Linear(384, 128) if decouple else None
        self.gate = (nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 128),
                                   nn.Sigmoid()) if gated else None)
        self.refiner = (nn.Sequential(nn.Linear(130, 64), nn.GELU(), nn.Linear(64, 1))
                        if refine else None)

    def forward(self, query, context, return_features=False):
        tokens = self.backbone.patch_tokens(query, context)
        base = self.backbone.fuse_tokens(tokens)
        features = self.attend(query, base)
        if self.gate is not None:
            gate = self.gate(torch.cat((base, features), dim=-1))
            features = base + gate * (features - base)
        fit_features = features
        if self.fit_fusion is not None:
            fit_features = self.fit_fusion(torch.cat((tokens.flatten(2), features), dim=-1))
        result = (self.backbone.classifier(features),
                  self.backbone.weight_head(fit_features).squeeze(-1),
                  F.normalize(self.normal_head(features.mean(dim=1)), dim=-1))
        return (*result, fit_features) if return_features else result

    def solve(self, query, weights, normal, features):
        center, radius = weighted_circle_fit(query, weights, normal, ridge=1e-4)
        if self.refiner is None:
            return center, radius, weights
        # Two differentiable updates from the original weights. Normalize the
        # distances by the estimated radius so no nominal radius is needed.
        for _ in range(2):
            offsets = query - center[:, None]
            signed = (offsets * normal[:, None]).sum(-1)
            projected = offsets - signed[..., None] * normal[:, None]
            radial = (projected.norm(dim=-1) - radius[:, None]).abs()
            residuals = torch.stack((radial, signed.abs()), -1) / radius[:, None, None].clamp_min(1e-6)
            factor = self.refiner(torch.cat((features, residuals), -1)).squeeze(-1).sigmoid()
            refined = weights * factor
            center, radius = weighted_circle_fit(query, refined, normal, ridge=1e-4)
        return center, radius, refined

    def fit(self, query, logits, weight_logits, normal, teacher_mask=None,
            teacher_ratio=0.0, *, features):
        mask = logits.softmax(-1)[..., 1].square()
        if teacher_mask is not None and teacher_ratio > 0:
            mask = (1 - teacher_ratio) * mask + teacher_ratio * teacher_mask.float()
        return self.solve_masked(query, mask, weight_logits, normal, features)

    def solve_masked(self, query, mask, weight_logits, normal, features):
        return self.solve(query, mask * (0.05 + 0.95 * weight_logits.sigmoid()), normal, features)


class GeometryExperiment(CircleNetExperiment):
    """C1 separates point weights, C2 fixes the center, C3 gates the two updates."""

    def __init__(self, variant):
        super().__init__(refine=True)
        self.variant = variant
        if variant == "C1":
            self.center_refiner = nn.Sequential(nn.Linear(130, 64), nn.GELU(), nn.Linear(64, 1))
        elif variant == "C3":
            self.update_gate = nn.Sequential(nn.Linear(132, 32), nn.GELU(), nn.Linear(32, 2),
                                             nn.Sigmoid())
        elif variant != "C2":
            raise ValueError(variant)

    @staticmethod
    def fixed_center_radius(query, center, normal, weights):
        delta = query - center[:, None]
        projected = delta - (delta * normal[:, None]).sum(-1, keepdim=True) * normal[:, None]
        # Weighted least squares in the squared radius with the center fixed.
        normalized = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
        return (normalized * projected.square().sum(-1)).sum(1).clamp_min(1e-12).sqrt()

    def solve(self, query, weights, normal, features):
        center, radius = weighted_circle_fit(query, weights, normal, ridge=1e-4)
        return self.refine(query, weights, normal, features, center, radius)

    def refine(self, query, weights, normal, features, center, radius):
        for _ in range(2):
            delta = query - center[:, None]
            height = (delta * normal[:, None]).sum(-1)
            planar = delta - height[..., None] * normal[:, None]
            radial = (planar.norm(dim=-1) - radius[:, None]).abs()
            scale = radius.clamp_min(1e-6)
            residuals = torch.stack((radial, height.abs()), -1) / scale[:, None, None]
            inputs = torch.cat((features, residuals), dim=-1)
            refined = weights * self.refiner(inputs).squeeze(-1).sigmoid()
            if self.variant == "C3":
                candidate, estimate = weighted_circle_fit(query, refined, normal, ridge=1e-4)
                normalized = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
                pooled = (inputs * normalized[..., None]).sum(1)
                shifts = torch.stack(((candidate - center).norm(dim=1),
                                      (estimate - radius).abs()), dim=1) / scale[:, None]
                gate = self.update_gate(torch.cat((pooled, shifts), dim=1))
                center = center + gate[:, :1] * (candidate - center)
                radius = radius + gate[:, 1] * (estimate - radius)
            else:
                if self.variant == "C1":
                    center_weights = weights * self.center_refiner(inputs).squeeze(-1).sigmoid()
                    center, _ = weighted_circle_fit(query, center_weights, normal, ridge=1e-4)
                radius = self.fixed_center_radius(query, center, normal, refined)
        return center, radius, refined


class CircleNet(GeometryExperiment):
    """Mainline C2 model. Input patches contain at most one circle."""

    def __init__(self):
        super().__init__("C2")

    def predict_circle(self, query, context):
        """Return boundary probabilities, fitted center, refined radius and normal."""
        logits, weights, normal, features = self(query, context, return_features=True)
        center, radius, _ = self.fit(query, logits, weights, normal, features=features)
        return logits.softmax(-1)[..., 1], center, radius, normal


class BoundaryCenter(CircleNet):
    """C2 with boundary-only center and learned radius weights."""

    def solve_masked(self, query, mask, weight_logits, normal, features):
        center, _ = weighted_circle_fit(query, mask, normal, ridge=1e-4)
        weights = mask * (0.05 + 0.95 * weight_logits.sigmoid())
        radius = self.fixed_center_radius(query, center, normal, weights)
        return self.refine(query, weights, normal, features, center, radius)


GEOMETRY_MODELS = {"C1": partial(GeometryExperiment, "C1"), "C2": CircleNet,
                   "C3": partial(GeometryExperiment, "C3")}


EXPERIMENTS = {
    **GEOMETRY_MODELS,
    "C4": BoundaryCenter,
    "B": partial(CircleNetExperiment, decouple=True),
    "C": partial(CircleNetExperiment, refine=True),
    "D": partial(CircleNetExperiment, decouple=True, gated=True),
    "E": partial(CircleNetExperiment, decouple=True, gated=True, refine=True),
}
