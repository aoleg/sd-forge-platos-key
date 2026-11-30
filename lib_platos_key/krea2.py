"""Krea 2's text engine for a Qwen 3.5 donor.

Forge Neo's own Krea 2 engine puts the prompt into Krea 2's chat template, has Qwen3-VL 4B read it, and cuts off
the system turn before handing twelve hidden layers to the image model, one per token.

This engine has the donor read the same text in Krea 2's own tokens. Qwen 3.5 has a larger vocabulary and joins
letters that Qwen3-VL keeps apart ("свер|нули" against "св|ер|ну|ли", "ГА" against "Г|А"); read in its own tokens,
the donor would hand Krea 2 fewer and differently cut positions than its encoder gives, and Krea 2 learned to draw
lettering from its own pieces. So the template is tokenized with Krea 2's tokenizer, each piece is given to the donor
as the Qwen 3.5 token of the same text (nearly every Qwen3-VL token has one; any other is read in Qwen 3.5 tokens),
and the donor's state at the last token of each piece becomes that piece's state. Krea 2 then gets exactly as many
positions as from its own encoder, and the key projects each.

The pictures of an edit still reach Krea 2 as latents. The donor does not see them: the key was fitted on text.
"""

import importlib
import json
import os

import torch
from backend.args import dynamic_args
from backend.nn.llm import llama
from backend.text_processing import emphasis
from backend.text_processing._comfy import INF, SDClipModel, SDTokenizer
from backend.text_processing.krea2_engine import Qwen3VL4BEngine

from .donor import PAD_TOKEN, PlatoQwen35
from .keys import KREA2, KeyInfo

TAG = "[Plato's Key]"
USER_TURN = "<|im_start|>user\n"
# One fixed sentence: a key made by this extension stores the donor's mean state for it at each of the key's layers.
# A fine-tune of the donor answers it differently enough (cosine about 0.75 to 0.85 in the deep layers, against 0.99
# for an abliterated or requantised copy) to tell which key was fitted on the encoder that is loaded.
PROBE = 'A photograph of a quiet street in the evening: two people talk beside a parked car, and a shop sign above them reads "BAKERY".'


def probe_states(engine, donor, layers, final_norm: bool):
    """The donor's mean state for PROBE at each of `layers`, read as the engine reads a prompt: [layers, width]."""
    ids = engine.tokenize(PROBE)
    cut = engine.prefix_end(ids)
    donor_ids, last = engine.pieces.read(ids)
    device = donor.get_input_embeddings().weight.device
    embeds = donor.get_input_embeddings()(torch.tensor([donor_ids], device=device)).float()
    _, states = llama.Qwen35_9B.forward(donor, None, None, embeds=embeds, num_tokens=[len(donor_ids)], intermediate_output=list(layers), final_layer_norm_intermediate=final_norm, dtype=torch.float32)
    return states[0, : len(layers)][:, last][:, cut:].float().mean(1).cpu()


class Pieces:
    """A text cut into one tokenizer's tokens and read with another's vocabulary."""

    def __init__(self, target_tokenizer, donor_tokenizer):
        self.target = target_tokenizer
        self.donor = donor_tokenizer
        self.vocabulary = donor_tokenizer.get_vocab()
        self.known: dict[int, list[int]] = {}

    def target_ids(self, text: str) -> list[int]:
        return self.target(text, add_special_tokens=False)["input_ids"]

    def donor_ids_of(self, target_id: int) -> list[int]:
        """The donor's tokens for the text of one target token: one token when the vocabulary has the same piece."""
        if target_id not in self.known:
            piece = self.target.convert_ids_to_tokens(target_id)
            if piece in self.vocabulary:
                self.known[target_id] = [self.vocabulary[piece]]
            else:
                self.known[target_id] = self.donor(self.target.convert_tokens_to_string([piece]), add_special_tokens=False)["input_ids"] or [PAD_TOKEN]
        return self.known[target_id]

    def read(self, target_ids: list[int]) -> tuple[list[int], list[int]]:
        """(the donor's tokens, the position of the last donor token of each target token)."""
        ids, last = [], []
        for target_id in target_ids:
            ids += self.donor_ids_of(target_id)
            last.append(len(ids) - 1)
        return ids, last


class PlatoKrea2Engine(Qwen3VL4BEngine):
    def __init__(self, text_encoder: PlatoQwen35, tokenizer, info: KeyInfo, target_tokenizer):
        # Forge Neo's engine is not built: its clip wrapper would pad with a Qwen3-VL token number
        self.info = info
        self.text_encoder = SDClipModel(text_encoder, layer=list(info.layers), layer_idx=None, special_tokens={"pad": PAD_TOKEN}, layer_norm_hidden_state=info.final_norm, enable_attention_masks=True, return_attention_masks=True)
        # the donor's own tokenizer: what code that writes with the donor (Prompt Expansion) takes from the engine
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=PAD_TOKEN)
        self.pieces = Pieces(target_tokenizer, tokenizer)
        # Forge Neo's form of the template ("{}" for the prompt), for code that reads it from the engine
        self.llama_template = info.template.replace("{", "{{").replace("}", "}}").replace("{{prompt}}", "{}")
        self.vision_block = ""
        self.user_turn = self.pieces.target_ids(USER_TURN)
        if len(self.user_turn) != 3:
            raise ValueError(f"{TAG} Krea 2's tokenizer reads {USER_TURN!r} as {len(self.user_turn)} tokens, not 3")
        self.pictures_noted = False
        text_encoder.armed = True

    def template(self, text: str) -> str:
        return self.info.template.replace("{prompt}", text.strip() if self.info.strip_prompt else text)

    def tokenize(self, texts):
        """Krea 2's tokens of the templated prompt: as many as Krea 2 reads (the prompt's length in the UI)."""
        if isinstance(texts, str):
            return self.pieces.target_ids(self.template(texts))
        return [self.pieces.target_ids(self.template(t)) for t in texts]

    def prefix_end(self, ids: list) -> int:
        """Where the user's turn begins in Krea 2's tokens: after the second <|im_start|> when "user" and a line
        break follow it, as Forge Neo's engine cuts it; 0 when the text has no such turn."""
        start, *rest = self.user_turn
        found = [i for i, token in enumerate(ids) if token == start][:2]
        if len(found) == 2 and ids[found[1] + 1 : found[1] + 3] == rest:
            return found[1] + 3
        return 0

    def choose(self) -> None:
        """Of several keys next to the text encoder, the one whose probe this encoder answers most alike; of keys
        fitted on the same encoder (the same answer to three places), one with a trained network on top."""
        donor = self.text_encoder.transformer
        scores = []
        for projection, info, probe in donor.candidates:
            answer = probe_states(self, donor, info.layers, info.final_norm)
            scores.append((float(torch.nn.functional.cosine_similarity(answer, probe.float(), dim=-1).mean()), projection, info))
        scores.sort(key=lambda item: (-round(item[0], 3), not item[2].has_residual))
        best, projection, info = scores[0]
        donor.attach(projection, info.name, info)
        donor.candidates = None
        donor.armed = True
        self.info = info
        others = ", ".join(f"{i.name} {s:.3f}" for s, _, i in scores[1:])
        print(f"{TAG} This text encoder matches {info.name} (probe {best:.3f}; {others}).")

    def encode(self, line: str):
        """[Krea 2's tokens after the system turn, layers, width] for one prompt."""
        if getattr(self.text_encoder.transformer, "candidates", None):
            self.choose()
        # Forge Neo's own engine trims the prompt; the key's prompts had no space around them either
        target_ids = self.tokenize(line.strip())
        donor_ids, last = self.pieces.read(target_ids)
        cond = self.text_encoder.encode_token_weights([[(token, 1.0) for token in donor_ids]])[0]
        cond = cond[:, :, last][:, :, self.prefix_end(target_ids) :]
        return cond.permute(0, 2, 1, 3).reshape(-1, cond.shape[1], cond.shape[3])

    def __call__(self, texts: list[str], images: list = ()) -> list:
        if images and not self.pictures_noted:
            print(f"{TAG} The Qwen 3.5 text encoder reads the prompt only: Krea 2 gets the pictures as latents, without the text encoder seeing them.")
            self.pictures_noted = True
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        zs, cache = [], {}
        for line in texts:
            if line not in cache:
                cache[line] = self.encode(line)
            zs.append(cache[line])
        return zs


_target_tokenizer = None


def krea2_tokenizer():
    """Krea 2's own tokenizer, from Forge Neo's bundled description of Krea 2, loaded once."""
    global _target_tokenizer
    if _target_tokenizer is None:
        from backend import loader
        from huggingface_guess import model_list

        repo = os.path.join(loader.HF, model_list.Krea2.huggingface_repo)
        with open(os.path.join(repo, "model_index.json"), encoding="utf-8") as handle:
            lib_name, cls_name = json.load(handle)["tokenizer"]
        _target_tokenizer = getattr(importlib.import_module(lib_name), cls_name).from_pretrained(os.path.join(repo, "tokenizer"))
    return _target_tokenizer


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
    try:
        target = krea2_tokenizer()
    except Exception as problem:  # noqa: BLE001 - the model then stops at its first prompt with the reason below
        print(f"{TAG} Krea 2's own tokenizer could not be loaded from Forge Neo's files ({type(problem).__name__}: {problem}), so the Qwen 3.5 text encoder cannot be used.")
        return False
    sd_model.text_processing_engine_qwen = PlatoKrea2Engine(transformer, engine.tokenizer.tokenizer, info, target)
    return True
