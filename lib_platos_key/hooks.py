"""Runtime hooks into Forge Neo's loader.

Forge Neo files every selected text encoder under the name of its own architecture and then builds the encoder
the checkpoint's architecture names. A Qwen 3.5 9B file selected for Krea 2 or MiniMax-H3-Image therefore ends up
where nothing reads it, and the load fails for want of the stock encoder. Two wrappers change that:

  replace_state_dict: after Forge Neo has filed the file, its tensors are moved to the place of the checkpoint's
  own text encoder. A key file is kept back instead of being filed.

  load_huggingface_component: the text encoder and the tokenizer of such a checkpoint are built by Forge Neo's own
  MOSS-Image branch (the Qwen 3.5 9B one), with the key attached.

Anything else goes to the original functions untouched: other checkpoints, a Qwen 3.5 file selected for MOSS-Image
(its native encoder), other components.
"""

import contextlib
import functools
import inspect
import json
import os

from . import fetch, keys
from .keys import H3, KREA2, TARGET_LABELS

TAG = "[Plato's Key]"
DONOR_WIDTH = 4096
SINK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "h3_token0_sink.safetensors")

# the checkpoint's own text encoder, as its architecture names it, for the models a key can serve
TARGET_OF = {"qwen3vl_4b.transformer": KREA2, "qwen3vl_32b.transformer": H3}

# attributes this module leaves on Forge Neo's description of the checkpoint being loaded
MARK = "platos_donor"  # the donor file, once its tensors stand in for the checkpoint's own text encoder
_TARGET = "platos_target"
_KEYS = "platos_keys"  # key files that were selected
_FILES = "platos_encoder_files"  # every file that put a language model into the text encoder's place

_original: dict = {}
_donor_name = ""  # the name Forge Neo files a Qwen 3.5 9B text encoder under
_moss_repo = ""  # the folder of Forge Neo's bundled MOSS-Image description (config and tokenizer of Qwen 3.5 9B)


class PlatoError(ValueError):
    """A model that cannot be loaded as selected; the text is written for the user."""


def check() -> str:
    """Why the hooks cannot work with this Forge Neo, in one sentence; empty when they can. Sets nothing up twice."""
    global _donor_name, _moss_repo
    try:
        from backend import loader
        from backend.nn.llm import llama
        from huggingface_guess import model_list
    except Exception as problem:  # noqa: BLE001 - whatever stops the import, Forge Neo stays as it is
        return f"Forge Neo's backend could not be imported ({type(problem).__name__}: {problem})"
    for owner, name in ((loader, "replace_state_dict"), (loader, "load_huggingface_component"), (llama, "Qwen35_9B"), (llama, "Qwen35Transformer"), (model_list, "MOSSImage")):
        if not hasattr(owner, name):
            return f"{owner.__name__}.{name} is gone"
    try:
        source = inspect.getsource(loader.load_huggingface_component)
    except (OSError, TypeError):
        source = ""
    # the swap of the encoder class works only while the loader looks the class up at the time of the call
    if "Qwen3_5Model" not in source or "import Qwen35_9B" not in source:
        return "the loader no longer builds Qwen 3.5 the way this extension redirects it"
    try:
        names = list(model_list.MOSSImage.clip_target(None))
        repo = os.path.join(loader.HF, model_list.MOSSImage.huggingface_repo)
        with open(os.path.join(repo, "model_index.json"), encoding="utf-8") as handle:
            index = json.load(handle)
        if len(names) != 1 or len(index["text_encoder"]) != 2 or len(index["tokenizer"]) != 2:
            raise ValueError("unexpected entries")
        if not os.path.isfile(os.path.join(repo, "text_encoder", "config.json")) or not os.path.isdir(os.path.join(repo, "tokenizer")):
            raise ValueError("its text encoder config or tokenizer is missing")
    except Exception as problem:  # noqa: BLE001 - whatever is wrong with it, the hooks are not installed
        return f"Forge Neo's MOSS-Image description cannot be read ({type(problem).__name__}: {problem})"
    _donor_name, _moss_repo = names[0], repo
    return ""


# --- what is being loaded -------------------------------------------------------------------------------------


def _is_guess(value) -> bool:
    return hasattr(value, "text_encoder_key_prefix") and hasattr(value, "clip_target")


def _guess_and_path(args: tuple, kwargs: dict):
    """Forge Neo calls replace_state_dict(sd, asd, [metadata,] guess, path): the description of the checkpoint is
    told by what it has, the path is the last argument."""
    values = [*args, *kwargs.values()]
    guess = kwargs.get("guess") or next((value for value in values if _is_guess(value)), None)
    path = kwargs.get("path", args[-1] if args else None)
    return guess, str(path) if isinstance(path, (str, os.PathLike)) else ""


def _encoder_name(guess):
    """The name of the checkpoint's own text encoder ("qwen3vl_4b.transformer"), or None when it has several or none."""
    target = getattr(guess, "clip_target", None)
    try:
        names = list(target(None) if callable(target) else target)
    except Exception:  # noqa: BLE001 - another model's description may need its state dict here; it is not ours
        return None
    return names[0] if len(names) == 1 else None


def _prefix(guess) -> str:
    return guess.text_encoder_key_prefix[0]


def _note(guess, name: str, value) -> None:
    kept = getattr(guess, name, None)
    if kept is None:
        kept = []
        setattr(guess, name, kept)
    if value not in kept:
        kept.append(value)


def _language_models(sd: dict, prefix: str) -> dict:
    """{name: id of the tensor} of the decoder layers under a prefix: what tells one language model from another."""
    return {name: id(tensor) for name, tensor in sd.items() if name.startswith(prefix) and ".layers." in name and ".visual." not in name}


# --- the two wrappers -----------------------------------------------------------------------------------------


def _replace_state_dict(original):
    @functools.wraps(original)
    def replace_state_dict(sd, asd, *args, **kwargs):
        guess, path = _guess_and_path(args, kwargs)
        if guess is None:
            return original(sd, asd, *args, **kwargs)
        if path and keys.inspect(path) is not None:
            # a key is no part of a model: it is kept for the text encoder it goes with
            _note(guess, _KEYS, path)
            return sd
        name = _encoder_name(guess)
        target = TARGET_OF.get(name)
        if target is None:
            return original(sd, asd, *args, **kwargs)

        prefix = _prefix(guess)
        filed, own = f"{prefix}{_donor_name}.", f"{prefix}{name}."
        before = {**_language_models(sd, filed), **_language_models(sd, own)}
        out = original(sd, asd, *args, **kwargs)
        donor = [key for key in out if key.startswith(filed)]
        for key in donor:
            out[own + key[len(filed) :]] = out.pop(key)
        after = _language_models(out, own)
        if any(before.get(key) != tensor for key, tensor in after.items()):
            _note(guess, _FILES, path)
            if donor:
                setattr(guess, MARK, path)
                setattr(guess, _TARGET, target)
        return out

    return replace_state_dict


@contextlib.contextmanager
def _swapped(module, name: str, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def _interrupted() -> bool:
    try:
        from modules import shared

        return bool(shared.state.interrupted)
    except Exception:  # noqa: BLE001 - outside the web UI nothing interrupts
        return False


def _download(target: str, folder: str) -> list[str]:
    return fetch.ensure(target, folder, should_stop=_interrupted)


def _sink():
    """The first-token vector of H3's own text encoder, shipped with the extension."""
    from safetensors.torch import load_file

    if not os.path.isfile(SINK_FILE):
        raise PlatoError(f"{TAG} {TARGET_LABELS[H3]} is not supported by this version of the extension yet: the first-token vector of its text encoder is not part of it.")
    tensors = load_file(SINK_FILE, device="cpu")
    return next(iter(tensors.values()))


def _text_encoder(original, guess, component_name, state_dict, extra, more):
    from backend.nn.llm import llama

    from .donor import PlatoQwen35
    from .projection import Projection

    donor, target = getattr(guess, MARK), getattr(guess, _TARGET)
    label = TARGET_LABELS[target]
    files = getattr(guess, _FILES, [])
    if len(files) > 1:
        raise PlatoError(f"{TAG} {len(files)} text encoders are selected for {label} ({', '.join(os.path.basename(path) for path in files)}). Select one under VAE / Text Encoder: the Qwen 3.5 file, or the model's own text encoder.")
    width = (getattr(guess, "unet_config", None) or {}).get("text_dim") if target == H3 else None
    try:
        found, passed = keys.resolve_all(getattr(guess, _KEYS, []), donor, target, DONOR_WIDTH, width, fetch=_download, choose_later=target == KREA2)
        loaded = [keys.load(info) for info in found]
    except (keys.KeyProblem, fetch.FetchError) as problem:
        raise PlatoError(f"{TAG} {problem}") from problem
    info, key = found[0], loaded[0]
    projection = Projection(key, sink=_sink() if target == H3 else None)
    candidates = [(Projection(k), k.info, k.probe) for k in loaded] if len(loaded) > 1 else None

    with open(os.path.join(_moss_repo, "model_index.json"), encoding="utf-8") as handle:
        lib_name, cls_name = json.load(handle)["text_encoder"]
    with _swapped(llama, "Qwen35_9B", PlatoQwen35):
        encoder = original(guess, component_name, lib_name, cls_name, _moss_repo, state_dict, *extra, **more)
    if not isinstance(encoder, PlatoQwen35):
        raise PlatoError(f"{TAG} Forge Neo built {type(encoder).__name__} from {os.path.basename(donor)}: this version of Forge Neo loads Qwen 3.5 differently, and the extension does not match it.")
    try:
        for candidate_projection, candidate_info, _ in candidates or []:
            encoder.attach(candidate_projection, candidate_info.name, candidate_info)  # each must fit this encoder
        encoder.attach(projection, info.name, info)
    except ValueError as problem:
        raise PlatoError(f"{TAG} {info.name} cannot be used with {os.path.basename(donor)}: {problem}.") from problem
    encoder.candidates = candidates
    if candidates:
        skipped = f" Passed over, as they carry no probe: {', '.join(i.name for i in passed)}." if passed else ""
        print(f"{TAG} {label} reads its prompt through {os.path.basename(donor)}. Keys next to it: {', '.join(i.name for i in found)}; the one fitted on this encoder is chosen at the first prompt.{skipped} The model's own text encoder is not loaded.")
    else:
        print(f"{TAG} {label} reads its prompt through {os.path.basename(donor)} and the key {info.name}. The model's own text encoder is not loaded.")
    return encoder


def _load_huggingface_component(original):
    @functools.wraps(original)
    def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict, *extra, **more):
        if getattr(guess, MARK, None) is None:
            if component_name == "text_encoder" and getattr(guess, _KEYS, None):
                selected = ", ".join(os.path.basename(path) for path in getattr(guess, _KEYS))
                print(f"{TAG} {selected}: a key is used only with a Qwen 3.5 text encoder selected for {TARGET_LABELS[KREA2]} or {TARGET_LABELS[H3]}. It is not used here.")
            return original(guess, component_name, lib_name, cls_name, repo_path, state_dict, *extra, **more)
        if component_name == "text_encoder":
            return _text_encoder(original, guess, component_name, state_dict, extra, more)
        if component_name == "tokenizer":
            with open(os.path.join(_moss_repo, "model_index.json"), encoding="utf-8") as handle:
                lib_name, cls_name = json.load(handle)["tokenizer"]
            return original(guess, component_name, lib_name, cls_name, _moss_repo, state_dict, *extra, **more)
        return original(guess, component_name, lib_name, cls_name, repo_path, state_dict, *extra, **more)

    return load_huggingface_component


# --- on and off -----------------------------------------------------------------------------------------------


def install() -> str:
    """Put the wrappers in place, once. Returns why they were not, or an empty string."""
    if _original:
        return ""
    reason = check()
    if reason:
        return reason
    from backend import loader

    _original.update(replace_state_dict=loader.replace_state_dict, load_huggingface_component=loader.load_huggingface_component)
    loader.replace_state_dict = _replace_state_dict(loader.replace_state_dict)
    loader.load_huggingface_component = _load_huggingface_component(loader.load_huggingface_component)
    return ""


def uninstall() -> None:
    """Take the wrappers out again, if nothing was wrapped around them since."""
    from backend import loader

    for name, original in _original.items():
        if getattr(getattr(loader, name), "__wrapped__", None) is original:
            setattr(loader, name, original)
    _original.clear()
