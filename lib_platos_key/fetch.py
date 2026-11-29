"""Download a published key when none is at hand.

When a Qwen 3.5 text encoder is selected for Krea 2 or MiniMax-H3-Image and no key is selected or lies next to it,
the key its authors published is downloaded once into the text encoder's folder, from a pinned revision, and
checked against its size and SHA-256. It is found there from then on.

Without a key the model cannot be loaded, so a failed download raises: the text says where to get the file by
hand. A failure is remembered for the session, so the next image does not wait for the same failure again.
"""

import hashlib
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass

from .keys import H3, KREA2, TARGET_LABELS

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


# the keys for a Qwen 3.5 9B donor, as published on 2026-11-29
DOWNLOADS = {
    KREA2: KeyDownload(
        repo="nynxz/PlatoKeys",
        revision="69c4f73db84c5cde2def8890da1ac06f27355ad0",
        filename="krea2/qwen35_9b_to_qwen3vl_4b_krea2_ridge.safetensors",
        size=251979624,
        sha256="9434293eb3a141186f297e5513bc995c326eb071bafb7f8f064fc217fceaf6ad",
        licence="Apache 2.0",
    ),
    H3: KeyDownload(
        repo="Alissonerdx/TE-PK-Minimax-H3",
        revision="973b0fb2c7a758f31c8874982070e94ad2fa1226",
        filename="qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_9b.safetensors",
        size=83923972,
        sha256="de45f4d045ea88eefa48f68f2332c0c356ea52f74eeca3b01eadb917aea37da3",
        licence="Apache 2.0",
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


def ensure(target: str, folder: str, *, should_stop: Callable[[], bool] | None = None, log: Callable[[str], None] = print, endpoint: str | None = None, progress: bool = True, sources: dict | None = None) -> str:
    """The path of the published key for `target` in `folder`, downloaded first. Raises FetchError.

    The message of a failure says how to get the file by hand. An interrupted download is not remembered as a
    failure: the next try resumes it.
    """
    source = (DOWNLOADS if sources is None else sources)[target]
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
