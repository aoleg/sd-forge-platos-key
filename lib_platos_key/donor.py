"""The donor: Forge Neo's own Qwen 3.5 9B with a key behind it.

Forge Neo's text engines ask a text encoder for hidden states and hand them to the image model. This class answers
with states in the space of the encoder the image model was built around: it reads its own states where the key
was fitted (the key's layers, with or without the final norm), and returns them projected.

Whatever layers the caller asks for are ignored: they are the target encoder's, and the key knows its own.

The language model itself is untouched. Code that writes text with it (webui-prompt-expansion) walks the layers
of `self.model` and never calls `forward`, so it sees a plain Qwen 3.5 9B with all its layers and its final norm.
"""

from backend.nn.llm import llama

from .projection import Projection

# <|endoftext|> in the Qwen 3.5 vocabulary, which Forge Neo's own engine pads with
PAD_TOKEN = 248044


class PlatoQwen35(llama.Qwen35_9B):
    # read by the MiniMax H3 extension's text engine: the key was fitted on text, so pictures are not shown to this
    # encoder, and an empty prompt is padded with this vocabulary's token
    sees_pictures = False
    pad_token = PAD_TOKEN

    def __init__(self, config_dict):
        super().__init__(config_dict)
        self.projection = None
        self.key_name = ""
        self.key_info = None  # keys.KeyInfo: the key's template and prefix strip, for the text engine
        # several keys that carry a probe: [(projection, info, probe)]; the text engine picks one at the first prompt
        self.candidates = None
        # a key of several maps needs this extension's text engine around it (template, prefix strip); until that
        # engine is in place, a forward pass would give the image model states it cannot read
        self.armed = False

    def attach(self, projection: Projection, key_name: str = "", info=None) -> None:
        if projection.in_features != self.model.config.hidden_size:
            raise ValueError(f"the key takes {projection.in_features}-wide states, the text encoder gives {self.model.config.hidden_size}-wide ones")
        taps = projection.layers
        if taps is not None and (list(taps) != sorted(set(taps)) or taps[-1] >= self.num_layers):
            raise ValueError(f"the key's layers {list(taps)} are not an ascending list below this encoder's {self.num_layers} layers")
        self.projection = projection
        self.key_name = key_name or getattr(info, "name", "")
        self.key_info = info
        self.armed = taps is None

    def forward(self, input_ids, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None, final_layer_norm_intermediate=True, dtype=None, embeds_info=None, **kwargs):
        projection = self.projection
        if projection is None:
            raise RuntimeError("[Plato's Key] the text encoder was loaded without its key")
        if not self.armed:
            raise RuntimeError("[Plato's Key] the text engine for this key is not in place, so the prompt cannot be encoded. Reload the model; if this stays, the extension does not match this version of Forge Neo.")
        common = dict(attention_mask=attention_mask, embeds=embeds, num_tokens=num_tokens, dtype=dtype, embeds_info=[] if embeds_info is None else embeds_info, **kwargs)
        if projection.layers is None:
            # the last state behind the final norm, which is what the engines take as "last"
            last, _ = super().forward(input_ids, intermediate_output=None, final_layer_norm_intermediate=True, **common)
            return projection(last), None
        taps = list(projection.layers)
        last, states = super().forward(input_ids, intermediate_output=taps, final_layer_norm_intermediate=projection.final_norm, **common)
        # [batch, taps, tokens, width], each the state entering that layer. Forge Neo's Qwen 3.5 stack also appends
        # the final state to a list of layers, asked for or not; ComfyUI, where the keys were fitted, does not
        if states is None or states.ndim != 4 or states.shape[1] not in (len(taps), len(taps) + 1):
            raise RuntimeError(f"[Plato's Key] asked the text encoder for {len(taps)} hidden states and got {None if states is None else list(states.shape)}: this version of Forge Neo reads layers differently")
        return last, projection(states[:, : len(taps)])
