"""Forge Neo runs this file when the extension is installed: it puts the loader hooks in place, and Krea 2's text
engine for a Qwen 3.5 text encoder each time a model is loaded."""

import sys
import traceback
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ENABLED = False

try:
    from lib_platos_key import hooks

    _reason = hooks.install()
    if _reason:
        print(f"{hooks.TAG} not enabled, Forge Neo is unchanged: {_reason}.")
    else:
        from modules import script_callbacks

        from lib_platos_key import krea2

        script_callbacks.on_model_loaded(krea2.install_engine, name="platos_key_krea2")
        ENABLED = True
except Exception:  # noqa: BLE001 - a failure here must leave Forge Neo working
    print("[Plato's Key] failed to enable, Forge Neo is unchanged:")
    traceback.print_exc()
