"""Download this extension's keys when none is at hand.

When a Qwen 3.5 text encoder is selected for Krea 2 and no key is selected or lies next to it, the keys published
with this extension are downloaded once into the text encoder's folder, from a pinned revision, and each is checked
against its size and SHA-256. They are found there from then on, and the one fitted on the encoder is chosen at the
first prompt. Keys are downloaded only from the extension's own repository; for a model without keys there, the
user puts the key file in place by hand.

Without a key the model cannot be loaded, so a failed download raises: the text says where to get the file by
hand. A failure is remembered for the session, so the next image does not wait for the same failure again.
"""

import hashlib
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass

from .keys import KREA2, TARGET_LABELS

CHUNK = 1 << 20
TAG = "[Plato's Key]"
CLIENT = "sd-forge-platos-key"


class FetchError(Exception):
    """A download that did not happen; the text is written for the user."""


class Stopped(FetchError):
    """The user interrupted while the download ran."""


@dataclass(frozen=True)
class KeyDownload:
    repo: str  # the Hugging Face repository
    revision: str  # the commit the file is taken from, so that it is always the same file
    filename: str  # its path in the repository
    size: int
    sha256: str
    licence: str

    @property
    def save_as(self) -> str:
        return self.filename.rsplit("/", 1)[-1]

    def url(self, endpoint: str | None = None) -> str:
        endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
        return f"{endpoint}/{self.repo}/resolve/{self.revision}/{self.filename}"

    def megabytes(self) -> str:
        return f"{self.size / 1e6:.0f} MB"


REPO = "aoleg/qwen3.5-9b-krea2-platos-keys"
REVISION = "3763c532ff8748c191a8f3c60b7668fcca2ed079"

# the keys for a Qwen 3.5 9B donor, as published on 2026-11-30: stock (key v2 with the projector) and the FLUX 3
# prompt upsampler; each carries a probe, so both are downloaded and the right one is chosen at the first prompt
DOWNLOADS = {
    KREA2: (
        KeyDownload(
            repo=REPO,
            revision=REVISION,
            filename="qwen35_9b_to_qwen3vl_4b_krea2_pieces2_residual2.safetensors",
            size=416320208,
            sha256="b15c9f2c639eaaf45d92fac8546444d1f7c170b4b83ff37a27a1b3734a48ad7f",
            licence="AGPL-3.0",
        ),
        KeyDownload(
            repo=REPO,
            revision=REVISION,
            filename="qwen35_9b_flux3_upsampler_to_qwen3vl_4b_krea2_pieces2_ridge.safetensors",
            size=252176480,
            sha256="ec930881a994ff8bc8b0a2925be09642d5a01a34c8d336e4d3eb2004793c88a8",
            licence="AGPL-3.0",
        ),
    ),
}

_lock = threading.Lock()
_failed: dict[str, str] = {}  # target path -> the whole message; not tried again in this session


def forget_failures() -> None:
    _failed.clear()


def _explain(problem: Exception, host: str) -> str:
    """One readable sentence for a network or disk error."""
    import requests

    if isinstance(problem, FetchError):
        return str(problem)
    if isinstance(problem, requests.exceptions.HTTPError):
        code = getattr(problem.response, "status_code", 0)
        meaning = {401: "the server asks for a login", 403: "the server refused access", 404: "the file is not there any more", 429: "the server is limiting downloads right now"}.get(code, "the server reported an error" if code >= 500 else "the request was refused")
        return f"{host} answered {code} ({meaning})"
    if isinstance(problem, requests.exceptions.SSLError):
        return f"no secure connection to {host} ({type(problem).__name__})"
    if isinstance(problem, requests.exceptions.Timeout):
        return f"{host} did not answer in time"
    if isinstance(problem, requests.exceptions.ConnectionError):
        return f"no connection to {host} (offline, blocked, or the address does not resolve)"
    if isinstance(problem, requests.exceptions.RequestException):
        return f"the download from {host} broke off ({type(problem).__name__})"
    if isinstance(problem, PermissionError):
        return f"no permission to write there ({problem.strerror or problem})"
    if isinstance(problem, OSError):
        return f"the file could not be written ({problem.strerror or problem})"
    return f"{type(problem).__name__}: {problem}"


def download(source: KeyDownload, target: str, *, should_stop: Callable[[], bool] | None = None, endpoint: str | None = None, progress: bool = True) -> str:
    """Download `source` to `target`, resuming a part file, and check size and SHA-256. Raises FetchError."""
    import requests

    url = source.url(endpoint)
    host = url.split("/")[2]
    part = target + ".part"
    try:
        if os.path.exists(target):
            raise FetchError(f"{target} exists but is not the expected file; delete or rename it")
        os.makedirs(os.path.dirname(target), exist_ok=True)

        digest, have = hashlib.sha256(), 0
        if os.path.exists(part):
            if os.path.getsize(part) > source.size:
                os.remove(part)
            else:
                with open(part, "rb") as handle:
                    while block := handle.read(CHUNK):
                        digest.update(block)
                        have += len(block)
        free = shutil.disk_usage(os.path.dirname(target)).free
        if free < source.size - have + (64 << 20):
            raise FetchError(f"not enough free space in {os.path.dirname(target)}: {free / 1e6:.0f} MB free, {(source.size - have) / 1e6:.0f} MB needed")

        if have < source.size:
            headers = {"User-Agent": CLIENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            with requests.get(url, headers=headers, stream=True, timeout=(15, 60), allow_redirects=True) as response:
                if have and response.status_code == 416:  # the part file is already the whole file or longer
                    response.close()
                    os.remove(part)
                    return download(source, target, should_stop=should_stop, endpoint=endpoint, progress=progress)
                response.raise_for_status()
                if have and response.status_code != 206:  # the server sent the whole file again
                    digest, have = hashlib.sha256(), 0
                bar = None
                if progress:
                    try:
                        from tqdm import tqdm

                        bar = tqdm(total=source.size, initial=have, unit="B", unit_scale=True, unit_divisor=1000, desc=source.save_as, leave=False)
                    except Exception:  # noqa: BLE001 - a progress bar is not worth a failed download
                        bar = None
                try:
                    with open(part, "ab" if have else "wb") as handle:
                        for block in response.iter_content(CHUNK):
                            if should_stop is not None and should_stop():
                                raise Stopped("the download was interrupted; what was downloaded is kept, and the next try goes on from there")
                            handle.write(block)
                            digest.update(block)
                            have += len(block)
                            if bar is not None:
                                bar.update(len(block))
                            if have > source.size:
                                break
                finally:
                    if bar is not None:
                        bar.close()

        if have < source.size:
            raise FetchError(f"the connection to {host} closed after {have / 1e6:.0f} of {source.megabytes()}; what was downloaded is kept and the download resumes next time")
        if have != source.size or digest.hexdigest() != source.sha256:
            os.remove(part)
            raise FetchError(f"what {host} sent is not the expected file (size or SHA-256 differs); it was deleted")
        os.replace(part, target)
        return target
    except FetchError:
        raise
    except Exception as problem:
        raise FetchError(_explain(problem, host)) from problem


def ensure(target: str, folder: str, *, should_stop: Callable[[], bool] | None = None, log: Callable[[str], None] = print, endpoint: str | None = None, progress: bool = True, sources: dict | None = None) -> list[str]:
    """The paths of the published keys for `target` in `folder`, downloaded first. Raises FetchError.

    sources: {target: KeyDownload or a tuple of them}; DOWNLOADS when None. The message of a failure says how to
    get the file by hand. An interrupted download is not remembered as a failure: the next try resumes it.
    """
    entry = (DOWNLOADS if sources is None else sources).get(target)
    if not entry:
        raise FetchError(f"No key for {TARGET_LABELS[target]} is next to the text encoder, and none is published for download. Put the key file into {folder}.")
    return [_ensure_one(source, target, folder, should_stop=should_stop, log=log, endpoint=endpoint, progress=progress) for source in (entry if isinstance(entry, tuple) else (entry,))]


def _ensure_one(source: KeyDownload, target: str, folder: str, *, should_stop, log, endpoint, progress) -> str:
    label = TARGET_LABELS[target]
    path = os.path.join(str(folder), source.save_as)
    with _lock:
        if path in _failed:
            raise FetchError(_failed[path])
        resumed = os.path.exists(path + ".part")
        log(f"{TAG} {'Going on with the download of' if resumed else 'No key for ' + label + ' is next to the text encoder. Downloading'} {source.filename} of {source.repo} on Hugging Face ({source.megabytes()}, {source.licence}) to {folder}")
        try:
            download(source, path, should_stop=should_stop, endpoint=endpoint, progress=progress)
        except Stopped:
            raise
        except FetchError as problem:
            message = f"The key for {label} could not be downloaded: {problem}. To get it by hand, download {source.url(endpoint)} and put it into {folder}. The download is tried again after a restart of Forge."
            _failed[path] = message
            raise FetchError(message) from problem
        log(f"{TAG} The key is saved and its SHA-256 is verified. It is found there from now on.")
        return path
