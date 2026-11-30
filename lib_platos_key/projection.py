"""A key as a module: donor hidden states in, the target encoder's states out.

y = (x - mean_in) @ W.T + mean_out for every token, one map per hidden layer the image model reads, plus, for a key
that carries one, a small trained network per map on the same input (keys.RESIDUAL_TENSORS). Computed in fp32, as
both reference packs do, on whatever device the states are on: the weights follow the states, wherever Forge keeps
this module.
"""

import torch
from torch import nn

from .keys import Key


def _fixed(tensor: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(tensor.detach(), requires_grad=False)


class Projection(nn.Module):
    """sink: for a key of one map, the target encoder's state of the first token. In a causal model the first token
    sees only itself, so the target gives it one fixed vector whatever the prompt; a linear map from the donor does
    not reproduce that vector, and the image model was trained with it in place."""

    def __init__(self, key: Key, sink: torch.Tensor | None = None):
        super().__init__()
        self.layers = key.info.layers
        self.final_norm = key.info.final_norm
        # the weight stays in the file's dtype (fp16 for the published keys) and is cast map by map when used
        self.weight = _fixed(key.weight)
        self.mean_in = _fixed(key.mean_in.to(torch.float32))
        self.mean_out = _fixed(key.mean_out.to(torch.float32))
        if sink is not None:
            if self.maps != 1:
                raise ValueError("a first-token vector goes with a key of one map")
            if sink.numel() != self.out_features:
                raise ValueError(f"the first-token vector is {sink.numel()} wide, the key gives {self.out_features}-wide states")
            self.sink = _fixed(sink.reshape(-1).to(torch.float32))
        else:
            self.sink = None
        # the network's matrices stay in the file's dtype too; its standardisation is fp32
        self.residual = None
        if key.residual is not None:
            self.residual = nn.ParameterDict({name: _fixed(t if name in ("w1", "w2") else t.to(torch.float32)) for name, t in key.residual.items()})

    @property
    def maps(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[2]

    @property
    def out_features(self) -> int:
        return self.weight.shape[1]

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """[batch, tokens, in] for a key of one map, [batch, maps, tokens, in] for several; the same shape with
        `out` in place of `in`, in fp32."""
        stacked = states.ndim == 4
        x = states if stacked else states.unsqueeze(1)
        if x.ndim != 4 or x.shape[1] != self.maps or x.shape[-1] != self.in_features:
            expected = f"[batch, {self.maps}, tokens, {self.in_features}]" if self.maps > 1 else f"[batch, tokens, {self.in_features}]"
            raise ValueError(f"the key takes states of shape {expected}, and got {list(states.shape)}")
        x = x.to(torch.float32)
        out = x.new_empty((*x.shape[:-1], self.out_features))
        for n in range(self.maps):
            out[:, n] = nn.functional.linear(x[:, n] - self.mean_in[n].to(x), self.weight[n].to(x), self.mean_out[n].to(x))
            if self.residual is not None:
                r = self.residual
                z = (x[:, n] - r["mean"][n].to(x)) / r["std"][n].to(x)
                hidden = nn.functional.gelu(torch.addmm(r["b1"][n].to(x), z.flatten(0, 1), r["w1"][n].to(x)))
                out[:, n] += torch.addmm(r["b2"][n].to(x), hidden, r["w2"][n].to(x)).view_as(out[:, n])
        if self.sink is not None and out.shape[2]:
            out[:, 0, 0] = self.sink.to(out)
        return out if stacked else out.squeeze(1)
