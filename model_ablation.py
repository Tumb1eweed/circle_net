"""Current Circle-Net controls for patch fusion and fitting weights."""

from torch import nn

from model_v2 import CircleNetV2
from repro_model import CircleNetRepro


class ConcatenationBackbone(CircleNetRepro):
    def __init__(self, squeeze_excitation=False):
        super().__init__()
        del self.fusion
        self.projection = nn.Linear(256, 128)
        self.gate = None
        if squeeze_excitation:
            self.gate = nn.Sequential(nn.Linear(128, 8), nn.ReLU(),
                                      nn.Linear(8, 128), nn.Sigmoid())

    def fuse_tokens(self, tokens):
        if self.gate is not None:
            # Squeeze over each query's two patch tokens, then gate their channels.
            tokens = tokens * self.gate(tokens.mean(dim=-2)).unsqueeze(-2)
        return self.projection(tokens.flatten(start_dim=-2))


class CircleNetConcat(CircleNetV2):
    def __init__(self):
        super().__init__()
        self.backbone = ConcatenationBackbone()


class CircleNetSE(CircleNetV2):
    def __init__(self):
        super().__init__()
        self.backbone = ConcatenationBackbone(squeeze_excitation=True)


class CircleNetUniform(CircleNetV2):
    @staticmethod
    def fit(query, logits, weight_logits, normal, teacher_mask=None, teacher_ratio=0.0):
        # Keep the differentiable boundary mask, with a unit weight factor.
        return CircleNetV2.fit(query, logits, None, normal, teacher_mask, teacher_ratio)


class CircleNetConcatUniform(CircleNetConcat, CircleNetUniform):
    pass


ABLATION_MODELS = {
    "concat_fit": CircleNetConcat,
    "se_fit": CircleNetSE,
    "fit_uniform": CircleNetUniform,
    "concat_uniform": CircleNetConcatUniform,
}
