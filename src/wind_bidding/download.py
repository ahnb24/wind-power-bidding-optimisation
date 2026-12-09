"""Small public-data requests with validation and bounded retries."""

from contextlib import contextmanager
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def fetch(url: str, *, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "wind-power-bidding-optimisation/0.1"}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}"

    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=25) as response:
                if byte_range is None:
                    return response.read()
                returned_range = response.headers.get("Content-Range", "")
                if response.status != 206 or not returned_range.startswith(f"bytes {start}-{end}/"):
                    raise ValueError(f"Invalid range response: {response.status}, {returned_range}")
                expected_size = end - start + 1
                content = response.read(expected_size + 1)
                if len(content) != expected_size:
                    raise IncompleteRead(content, expected_size - len(content))
                return content
        except (URLError, TimeoutError, IncompleteRead) as error:
            permanent = isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}
            if attempt == 2 or permanent:
                raise
            sleep(2 ** attempt)
    raise RuntimeError("Download attempts exhausted")


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".part",
                            delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_atomic(path: Path, content: bytes) -> None:
    with atomic_output(path) as temporary:
        temporary.write_bytes(content)


def cached_download(path: Path, url: str) -> bytes:
    if path.exists():
        return path.read_bytes()
    content = fetch(url)
    write_atomic(path, content)
    return content
