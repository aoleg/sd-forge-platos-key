"""Plato's Key files: the two published layouts, read into one form.

A key is a linear map fitted in closed form (ridge regression) from the hidden states of one text encoder, the
donor, to those of another: y = (x - mean_in) @ W + mean_out for every token. A key for an image model that reads
several hidden layers holds one map per layer.

Two layouts are read:

  Nynxz (github.com/Nynxz/ComfyUI-PlatoKeys, "*_ridge"): tensors "weight" [d_target, d_source] or
  [layers, d_target, d_source] with the scale already inside, "mu_x" and "mu_y"; the conditions of the calibration
  (layers, norm, chat template, prefix strip) are "plato.*" entries of the header metadata.

  Alissonerdx (github.com/alisson-anjos/ComfyUI-H3-Text-Encoders, "*_pk_ridge_*"): tensors "R" [d_donor, d_target],
  "scale", "donor_mean" and "target_mean", applied as ((x - donor_mean) @ R) * scale + target_mean.

A file is told by its tensors and its metadata, never by its name. Torch and safetensors only: nothing here knows
Forge.
"""

import functools
import json
import os
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

# the image models a key can be for
KREA2 = "krea2"
H3 = "h3"
TARGET_LABELS = {KREA2: "Krea 2", H3: "MiniMax-H3-Image"}

NYNXZ = "nynxz"
ALISSONERDX = "alissonerdx"

# a key is at most a few hundred megabytes; anything larger in the folder is a model, and its header is not read
MAX_KEY_BYTES = 600 << 20
MAX_HEADER_BYTES = 64 << 20

_NYNXZ_TENSORS = {"weight", "mu_x", "mu_y"}
# "probe": written by this extension's fitting, the donor's mean state at each of the key's layers for one fixed
# sentence (krea2.PROBE); with several keys next to a text encoder it tells which one was fitted on that encoder
_NYNXZ_KNOWN = _NYNXZ_TENSORS | {"scale", "source_token_rms", "target_token_rms", "probe"}
# "residual.*": written by this extension's training, a small network per map added to the linear map's output:
# ((x - mean) / std) @ w1 + b1 -> GELU -> @ w2 + b2. All six or none.
RESIDUAL_TENSORS = ("mean", "std", "w1", "b1", "w2", "b2")
_RESIDUAL = {f"residual.{name}" for name in RESIDUAL_TENSORS}
_ALISSONERDX_TENSORS = {"R", "scale", "donor_mean", "target_mean"}

# Krea 2 reads twelve hidden layers of Qwen3-VL 4B, 2560 wide, behind its system prompt
KREA2_LAYERS = 12
KREA2_WIDTH = 2560
KREA2_STRIP = "krea2_user"


class KeyProblem(ValueError):
    """A key that cannot be used, or none that can; the text is written for the user."""


@dataclass(frozen=True)
class KeyInfo:
    """What a key file's header says. `problem` is why the file cannot be used at all, empty when it can."""

    path: str
    layout: str  # NYNXZ or ALISSONERDX
    target: str  # KREA2, H3, or "" for a key to something else
    d_source: int
    d_target: int
    layers: tuple[int, ...] | None  # the donor states read, each the state entering that layer; None: the last state
    final_norm: bool  # whether those states pass the donor's final norm
    template: str = ""  # the chat template the prompt goes into, with {prompt}; empty: the prompt as typed
    strip: str = ""  # KREA2_STRIP: the tokens up to the user's turn are cut off; empty: none are
    strip_prompt: bool = False  # whether the prompt is trimmed before it goes into the template
    problem: str = ""
    has_probe: bool = False  # it carries the donor's answer to the probe sentence (see _NYNXZ_KNOWN)
    has_residual: bool = False  # it carries a trained network on top of the linear map (see RESIDUAL_TENSORS)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def maps(self) -> int:
        return 1 if self.layers is None else len(self.layers)


@dataclass
class Key:
    """A key's tensors, in one form for both layouts."""

    info: KeyInfo
    weight: torch.Tensor  # [maps, d_target, d_source], as torch.nn.functional.linear takes it
    mean_in: torch.Tensor  # [maps, d_source], fp32
    mean_out: torch.Tensor  # [maps, d_target], fp32
    probe: torch.Tensor | None = None  # [maps, d_source], fp32, or None
    residual: dict[str, torch.Tensor] | None = None  # RESIDUAL_TENSORS by name, as stored, or None


# --- headers --------------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _read_header(path: str, size: int, changed: int) -> tuple[dict, dict]:
    with open(path, "rb") as handle:
        start = handle.read(8)
        if len(start) < 8:
            raise ValueError("not a safetensors file")
        (length,) = struct.unpack("<Q", start)
        if length > min(size - 8, MAX_HEADER_BYTES):
            raise ValueError("not a safetensors file")
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        raise ValueError("not a safetensors file")  # noqa: TRY004 - a wrong file, not a wrong argument
    metadata = header.pop("__metadata__", None)
    return header, metadata if isinstance(metadata, dict) else {}


def read_header(path) -> tuple[dict, dict]:
    """(tensors {name: {"dtype", "shape", ...}}, metadata) of a .safetensors file, without reading any tensor.

    Raises OSError or ValueError. A file that changed on disk is read again.
    """
    path = os.path.abspath(str(path))
    stat = os.stat(path)
    return _read_header(path, stat.st_size, stat.st_mtime_ns)


def _shape(tensors: dict, name: str) -> list:
    return list(tensors.get(name, {}).get("shape", []))


def _flag(value) -> bool:
    return str(value).strip().lower() == "true"


def _first(problems: list) -> str:
    return problems[0] if problems else ""


def _nynxz(path: str, tensors: dict, metadata: dict) -> KeyInfo:
    def entry(name: str, default: str = "") -> str:
        return str(metadata.get(f"plato.{name}", default))

    problems = []
    weight = _shape(tensors, "weight")
    if len(weight) not in (2, 3):
        return KeyInfo(path, NYNXZ, "", 0, 0, None, True, problem="its weight is neither one map nor a stack of maps")
    maps = weight[0] if len(weight) == 3 else 1
    d_target, d_source = weight[-2], weight[-1]

    for name in sorted(set(tensors) - _NYNXZ_KNOWN - _RESIDUAL):
        if name.startswith("pooled_"):
            problems.append("it also maps a pooled embedding, which the image models here do not take")
        elif name in ("target_prefix", "target_suffix"):
            problems.append("it adds fixed tokens of the target encoder around the prompt, which is not supported")
        else:
            problems.append(f'it holds a tensor this extension does not know ("{name}")')

    means = ([maps, d_source], [maps, d_target]) if len(weight) == 3 else ([d_source], [d_target])
    if (_shape(tensors, "mu_x"), _shape(tensors, "mu_y")) != means:
        problems.append("its mean vectors do not fit its weight")
    has_probe = "probe" in tensors
    if has_probe and _shape(tensors, "probe") != [maps, d_source]:
        problems.append("its probe does not fit its weight")
    present = _RESIDUAL & set(tensors)
    has_residual = bool(present)
    if present and present != _RESIDUAL:
        problems.append("its trained network is incomplete")
    elif present:
        hidden = _shape(tensors, "residual.b1")[-1:] or [0]
        expected = {
            "mean": [maps, d_source],
            "std": [maps, d_source],
            "w1": [maps, d_source, *hidden],
            "b1": [maps, *hidden],
            "w2": [maps, *hidden, d_target],
            "b2": [maps, d_target],
        }
        if len(weight) != 3 or any(_shape(tensors, f"residual.{name}") != shape for name, shape in expected.items()):
            problems.append("its trained network does not fit its weight")

    spec = entry("source_layer", "last").strip()
    layers = None
    if spec.startswith("["):
        try:
            parsed = json.loads(spec)
        except ValueError:
            parsed = None
        if isinstance(parsed, list) and parsed and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in parsed):
            layers = tuple(parsed)
        else:
            problems.append(f"its list of layers cannot be read ({spec})")
    elif spec.lower() != "last":
        problems.append(f'it reads the donor at "{spec}", and only keys for the last state or for a list of layers are supported')
    if layers is not None and len(weight) == 2:
        problems.append("it joins several donor layers into one map, which is not supported")
    elif layers is not None and len(layers) != maps:
        problems.append(f"it names {len(layers)} layers for {maps} maps")
    elif layers is None and len(weight) == 3:
        problems.append("it holds a stack of maps but names no list of layers")

    strip = entry("strip_prefix_mode").strip()
    if strip not in ("", KREA2_STRIP):
        problems.append(f'it cuts the prompt\'s prefix in a way this extension does not know ("{strip}")')
    template = entry("source_template")
    if template and template.count("{prompt}") != 1:
        problems.append("its chat template has no single {prompt} place")

    target = KREA2 if entry("target_preset").strip().lower() == KREA2 else ""
    final_norm = True if layers is None else _flag(entry("source_layer_norm", "false"))
    return KeyInfo(path, NYNXZ, target, d_source, d_target, layers, final_norm, template, strip, _flag(entry("strip_prompt", "false")), _first(problems), has_probe, has_residual)


def _alissonerdx(path: str, tensors: dict, metadata: dict) -> KeyInfo:
    problems = []
    matrix = _shape(tensors, "R")
    if len(matrix) != 2:
        return KeyInfo(path, ALISSONERDX, "", 0, 0, None, True, problem="its matrix R is not one map")
    d_source, d_target = matrix

    extra = sorted(set(tensors) - _ALISSONERDX_TENSORS)
    if any(name.startswith(("te_lora.", "vis_lora.")) for name in extra) or _flag(metadata.get("has_te_lora", "")):
        problems.append("it is a pk_lora key: it carries LoRA weights for the text encoder, and only pure projection keys (pk_ridge) are supported")
    elif any(name.startswith("vision_") for name in extra):
        problems.append("it carries a projection for pictures, and only text keys (pk_ridge) are supported")
    elif extra:
        problems.append(f'it holds a tensor this extension does not know ("{extra[0]}")')

    if (_shape(tensors, "donor_mean"), _shape(tensors, "target_mean")) != ([d_source], [d_target]):
        problems.append("its mean vectors do not fit its matrix")
    scale = _shape(tensors, "scale")
    if scale not in ([], [1]):
        problems.append("its scale is not one number")

    if str(metadata.get("donor_layers", "")).strip():
        problems.append("it joins several donor layers into one map, which is not supported")
    alignment = str(metadata.get("alignment", "")).strip()
    if alignment:
        problems.append(f'it was fitted across two tokenizers ("{alignment}"), and only keys for a donor with the target\'s own tokens are supported')
    tap = str(metadata.get("donor_layer", metadata.get("tap_layer", "-1"))).strip()
    if tap != "-1":
        problems.append(f"it reads the donor at layer {tap}, and only keys for the last state are supported")

    aim = f'{metadata.get("target_model", "")} {metadata.get("target_layer", "")}'.lower()
    target = H3 if ("h3" in aim or "32b" in aim) else ""
    return KeyInfo(path, ALISSONERDX, target, d_source, d_target, None, True, problem=_first(problems))


def inspect(path) -> KeyInfo | None:
    """What kind of key this file is, from its header alone; None for a file that is no key."""
    path = os.path.abspath(str(path))
    try:
        tensors, metadata = read_header(path)
    except (OSError, ValueError):
        return None
    names = set(tensors)
    if _ALISSONERDX_TENSORS <= names:
        return _alissonerdx(path, tensors, metadata)
    if _NYNXZ_TENSORS <= names:
        return _nynxz(path, tensors, metadata)
    return None


# --- which key ------------------------------------------------------------------------------------------------


def fits(info: KeyInfo, target: str, d_source: int, d_target: int | None = None) -> str:
    """Why this key cannot serve `target` behind a donor that gives `d_source`-wide states; empty when it can.

    d_target: the width the checkpoint reads, when it is known.
    """
    label = TARGET_LABELS[target]
    if info.problem:
        return info.problem
    if info.target != target:
        other = TARGET_LABELS.get(info.target)
        return f"it is a key for {other}, not for {label}" if other else f"it is not a key for {label}"
    if info.d_source != d_source:
        return f"it takes {info.d_source}-wide states, and the text encoder gives {d_source}-wide ones"
    if target == KREA2:
        if info.maps != KREA2_LAYERS or info.layers is None:
            return f"{label} reads {KREA2_LAYERS} layers, and it holds {info.maps} map{'s' if info.maps != 1 else ''}"
        if info.d_target != KREA2_WIDTH:
            return f"it gives {info.d_target}-wide states, and {label} reads {KREA2_WIDTH}-wide ones"
        if info.strip != KREA2_STRIP or not info.template:
            return f"it was not fitted behind {label}'s system prompt"
    if target == H3:
        if info.layers is not None or info.template or info.strip:
            return f"it was not fitted on the plain prompt that {label} reads"
        if d_target is not None and info.d_target != d_target:
            return f"it gives {info.d_target}-wide conditioning, and the checkpoint reads {d_target}"
    return ""


def find(folder, target: str, d_source: int, d_target: int | None = None) -> list[KeyInfo]:
    """The keys in `folder` (not below it) that fit, by name. Only headers are read."""
    found = []
    try:
        names = sorted(os.listdir(folder), key=str.lower)
    except OSError:
        return found
    for name in names:
        path = os.path.join(str(folder), name)
        try:
            if not name.lower().endswith(".safetensors") or not os.path.isfile(path) or os.path.getsize(path) > MAX_KEY_BYTES:
                continue
        except OSError:
            continue
        info = inspect(path)
        if info is not None and not fits(info, target, d_source, d_target):
            found.append(info)
    return found


def resolve(selected: Iterable, donor_path, target: str, d_source: int, d_target: int | None = None, fetch: Callable[[str, str], str | list[str]] | None = None) -> KeyInfo:
    """The one key for `target`; see resolve_all. Several candidates are an error here."""
    found, _ = resolve_all(selected, donor_path, target, d_source, d_target, fetch, choose_later=False)
    return found[0]


def resolve_all(selected: Iterable, donor_path, target: str, d_source: int, d_target: int | None = None, fetch: Callable[[str, str], str | list[str]] | None = None, choose_later: bool = True) -> tuple[list[KeyInfo], list[KeyInfo]]:
    """(candidates, keys passed over) for `target`: the selected key, else the keys next to the donor file, else the
    downloaded ones.

    With several keys next to the donor and choose_later, the ones that carry a probe are all candidates: the right
    one is told at the first prompt by the donor's answer to the probe sentence (krea2.choose); keys without a probe
    are then passed over. Without probes, several keys are an error that asks for one to be selected.

    selected: the key files the user selected, as paths. fetch(target, folder): downloads the published keys into
    the folder and returns their paths (or one path), or raises. Raises KeyProblem with a text for the user.
    """
    label = TARGET_LABELS[target]
    chosen = [inspect(path) for path in selected]
    chosen = [info for info in chosen if info is not None]
    if len(chosen) > 1:
        raise KeyProblem(f"{len(chosen)} key files are selected ({', '.join(info.name for info in chosen)}). Select one, or none: the key next to the text encoder is then found by itself.")
    if chosen:
        reason = fits(chosen[0], target, d_source, d_target)
        if reason:
            raise KeyProblem(f"{chosen[0].name} cannot be used here: {reason}. Deselect it, or select the key for {label}.")
        return [chosen[0]], []

    folder = os.path.dirname(os.path.abspath(str(donor_path)))
    found = find(folder, target, d_source, d_target)
    probed = [info for info in found if info.has_probe]
    if len(found) > 1 and choose_later and probed:
        return probed, [info for info in found if not info.has_probe]
    if len(found) > 1:
        raise KeyProblem(f"{len(found)} keys for {label} are next to {os.path.basename(str(donor_path))} ({', '.join(info.name for info in found)}). Select the one to use under VAE / Text Encoder.")
    if found:
        return [found[0]], []
    if fetch is None:
        raise KeyProblem(f"No key for {label} is next to {os.path.basename(str(donor_path))}. Put the key file into {folder}.")
    fetched = fetch(target, folder)
    for path in [fetched] if isinstance(fetched, str) else fetched:
        info = inspect(path)
        reason = "it is not a key file" if info is None else fits(info, target, d_source, d_target)
        if reason:
            raise KeyProblem(f"The downloaded key {os.path.basename(str(path))} cannot be used: {reason}.")
    # the downloaded keys are in the folder now: they are taken as if they had been there
    return resolve_all([], donor_path, target, d_source, d_target, None, choose_later)


# --- tensors --------------------------------------------------------------------------------------------------


def load(info: KeyInfo) -> Key:
    """Read the key's tensors. The weight keeps the file's dtype; the means are fp32."""
    from safetensors.torch import load_file

    if info.problem:
        raise KeyProblem(f"{info.name} cannot be used: {info.problem}.")
    tensors = load_file(info.path, device="cpu")
    if info.layout == NYNXZ:
        weight, mean_in, mean_out = tensors["weight"], tensors["mu_x"], tensors["mu_y"]
        if weight.ndim == 2:
            weight, mean_in, mean_out = weight[None], mean_in[None], mean_out[None]
    else:
        # x @ R is linear(x, R.T); the scale goes into the weight, as the other layout has it
        weight = tensors["R"].T
        scale = float(tensors["scale"].reshape(-1)[0])
        if scale != 1.0:
            weight = (weight.to(torch.float32) * scale).to(weight.dtype)
        weight = weight.contiguous()[None]
        mean_in, mean_out = tensors["donor_mean"][None], tensors["target_mean"][None]
    if tuple(weight.shape) != (info.maps, info.d_target, info.d_source):
        raise KeyProblem(f"{info.name} changed on disk since it was looked at.")
    probe = tensors.get("probe")
    residual = {name: tensors[f"residual.{name}"] for name in RESIDUAL_TENSORS} if info.has_residual else None
    return Key(info, weight, mean_in.to(torch.float32), mean_out.to(torch.float32), None if probe is None else probe.to(torch.float32), residual)
