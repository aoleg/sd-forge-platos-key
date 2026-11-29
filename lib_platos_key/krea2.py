"""Krea 2's text engine for a Qwen 3.5 donor.

Forge Neo's own Krea 2 engine puts the prompt into Krea 2's chat template, has Qwen3-VL 4B read it, and cuts off
the system turn before handing twelve hidden layers to the image model. It finds where to cut by token numbers of
the Qwen3-VL vocabulary. The Qwen 3.5 donor reads with another vocabulary, so this engine does the same work with
the donor's own numbers, and with the template stored in the key: the one the key was fitted behind.

The pictures of an edit still reach Krea 2 as latents. The donor does not see them: the key was fitted on text.
"""

from backend.args import dynamic_args
from backend.text_processing import emphasis
from backend.text_processing._comfy import INF, SDClipModel, SDTokenizer
from backend.text_processing.krea2_engine import Qwen3VL4BEngine

from .donor import PAD_TOKEN, PlatoQwen35
from .keys import KREA2, KeyInfo

TAG = "[Plato's Key]"
USER_TURN = "<|im_start|>user\n"


class PlatoKrea2Engine(Qwen3VL4BEngine):
    def __init__(self, text_encoder: PlatoQwen35, tokenizer, info: KeyInfo):
        # Forge Neo's engine is not built: its clip wrapper would pad with a Qwen3-VL token number
        self.info = info
        self.text_encoder = SDClipModel(text_encoder, layer=list(info.layers), layer_idx=None, special_tokens={"pad": PAD_TOKEN}, layer_norm_hidden_state=info.final_norm, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=PAD_TOKEN)
        # Forge Neo's form of the template ("{}" for the prompt), for code that reads it from the engine
        self.llama_template = info.template.replace("{", "{{").replace("}", "}}").replace("{{prompt}}", "{}")
        self.vision_block = ""
        self.user_turn = tokenizer(USER_TURN, add_special_tokens=False)["input_ids"]
        if len(self.user_turn) != 3:
            raise ValueError(f"{TAG} the text encoder's tokenizer reads {USER_TURN!r} as {len(self.user_turn)} tokens, not 3")
        self.pictures_noted = False
        text_encoder.armed = True

    def template(self, text: str) -> str:
        return self.info.template.replace("{prompt}", text.strip() if self.info.strip_prompt else text)

    def tokenize(self, texts):
        if isinstance(texts, str):
            return self.tokenizer.tokenizer(self.template(texts), add_special_tokens=False)["input_ids"]
        return [self.tokenizer.tokenizer(self.template(t), add_special_tokens=False)["input_ids"] for t in texts]

    def prefix_end(self, ids: list) -> int:
        """Where the user's turn begins: after the second <|im_start|> when "user" and a line break follow it, as
        the key's calibration cut it; 0 when the text has no such turn."""
        start, *rest = self.user_turn
        found = [i for i, token in enumerate(ids) if token == start][:2]
        if len(found) == 2 and ids[found[1] + 1 : found[1] + 3] == rest:
            return found[1] + 3
        return 0

    def __call__(self, texts: list[str], images: list = ()) -> list:
        if images and not self.pictures_noted:
            print(f"{TAG} The Qwen 3.5 text encoder reads the prompt only: Krea 2 gets the pictures as latents, without the text encoder seeing them.")
            self.pictures_noted = True
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        zs, cache = [], {}
        for line in texts:
            if line not in cache:
                # Forge Neo's own engine trims the prompt; the key's prompts had no space around them either
                chunk = self.tokenizer.tokenize_with_weights(self.template(line.strip()), disable_weights=True)
                cond = self.text_encoder.encode_token_weights(chunk)[0]
                cut = self.prefix_end([token for token, _ in chunk[0]])
                cond = cond[:, :, cut:]
                cache[line] = cond.permute(0, 2, 1, 3).reshape(-1, cond.shape[1], cond.shape[3])
            zs.append(cache[line])
        return zs


def install_engine(sd_model) -> bool:
    """Called by Forge Neo when a model is loaded: a Krea 2 model whose text encoder is the donor gets this engine.
    Returns whether it was put in place."""
    engine = getattr(sd_model, "text_processing_engine_qwen", None)
    transformer = getattr(getattr(engine, "text_encoder", None), "transformer", None)
    info = getattr(transformer, "key_info", None)
    if not isinstance(transformer, PlatoQwen35) or info is None or info.target != KREA2:
        return False
    if isinstance(engine, PlatoKrea2Engine):
        return False
    if type(engine) is not Qwen3VL4BEngine:
        print(f"{TAG} Krea 2's text engine was replaced by something else ({type(engine).__name__}), so the Qwen 3.5 text encoder cannot be used. Disable the other extension, or select Krea 2's own text encoder.")
        return False
    sd_model.text_processing_engine_qwen = PlatoKrea2Engine(transformer, engine.tokenizer.tokenizer, info)
    return True
