"""Where a GameWAM clip's raw VPT segment lives, and reading only what is needed.

OpenAI serves each contractor segment as an MP4 (``<stem>.mp4``) and a JSONL
of per-tick actions and statistics (``<stem>.jsonl``) under
``VPT_BASE_URL + "data/<release>/<stem>"``, e.g.
``data/7.6/scaly-fuchsia-wasp-f153ac423f61-20220105-154159``. GameWAM names
the segment ``data_<release>_<stem>`` (its downloader replaces ``/`` by ``_``;
``download_vpt.py``). Some segments are no longer served (HTTP 404).

The storage answers byte-range requests, so the video is read through
``HttpRangeFile`` (only the blocks the decoder asks for) and the JSONL is read
as a stream, stopped once the window's last tick has been read.
"""

from __future__ import annotations

import http.client
import io
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

T = TypeVar("T")

VPT_BASE_URL = "https://openaipublic.blob.core.windows.net/minecraft-rl/"
HTTP_TIMEOUT_S = 60
HTTP_ATTEMPTS = 6  # tries per request; connection resets do happen (seen 2026-10-14)

# "data_<release>_<stem>", e.g. "data_7.6_scaly-fuchsia-wasp-f153ac423f61-20220105-154159".
_RAW_FILE_NAME = re.compile(r"^data_(?P<release>\d+(?:\.\d+)*)_(?P<stem>[^/_]+)$")


@dataclass(frozen=True)
class SegmentUrls:
    """The two files of one raw VPT segment."""

    video: str  # MP4, 640×360, 20 fps
    actions: str  # JSONL, one JSON object per video frame


def segment_urls(raw_file_name: str, base_url: str = VPT_BASE_URL) -> SegmentUrls:
    """URLs of the raw segment GameWAM calls ``raw_file_name``."""
    match = _RAW_FILE_NAME.match(raw_file_name)
    if match is None:
        raise ValueError(f"unrecognised raw_file_name: {raw_file_name!r}")
    stem = f"{base_url}data/{match.group('release')}/{match.group('stem')}"
    return SegmentUrls(video=f"{stem}.mp4", actions=f"{stem}.jsonl")


def _urlopen(url: str, headers: dict[str, str] | None = None, method: str = "GET") -> Any:
    request = urllib.request.Request(url, headers=headers or {}, method=method)
    return urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S)


def _retrying(action: Callable[[], T]) -> T:
    """Run ``action``, retrying network failures; an HTTP 4xx answer is final."""
    for attempt in range(HTTP_ATTEMPTS):
        try:
            return action()
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == HTTP_ATTEMPTS - 1:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException):
            if attempt == HTTP_ATTEMPTS - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP that fetches fixed-size blocks on demand.

    PyAV (FFmpeg) reads through it, so seeking in a video downloads only the
    container index and the blocks around the frames decoded. Fetched blocks
    are kept for the file's lifetime; ``bytes_fetched`` counts the download.
    """

    def __init__(self, url: str, block_size: int = 1 << 20) -> None:
        """Ask the server for the file size (raises ``HTTPError`` 404 if it is gone)."""
        super().__init__()
        self.url = url
        self.block_size = block_size
        self.bytes_fetched = 0
        self._position = 0
        self._blocks: dict[int, bytes] = {}
        self.size = _retrying(lambda: _content_length(url))

    def readable(self) -> bool:
        """Always readable."""
        return True

    def seekable(self) -> bool:
        """Always seekable."""
        return True

    def tell(self) -> int:
        """Current byte offset."""
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move to ``offset`` (relative to start, current position or end)."""
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self.size}[whence]
        self._position = base + offset
        return self._position

    def readinto(self, buffer: Any) -> int:
        """Fill ``buffer`` from the current position; 0 at end of file."""
        view = memoryview(buffer).cast("B")
        n = min(len(view), self.size - self._position)
        if n <= 0:
            return 0
        done = 0
        while done < n:
            block, offset = divmod(self._position + done, self.block_size)
            data = self._block(block)[offset : offset + n - done]
            view[done : done + len(data)] = data
            done += len(data)
        self._position += n
        return n

    def _block(self, index: int) -> bytes:
        if index not in self._blocks:
            first = index * self.block_size
            last = min(self.size, first + self.block_size) - 1
            data = _fetch_range(self.url, first, last)
            self._blocks[index] = data
            self.bytes_fetched += len(data)
        return self._blocks[index]


def _content_length(url: str) -> int:
    with _urlopen(url, method="HEAD") as response:
        return int(response.headers["Content-Length"])


def _fetch_range(url: str, first: int, last: int) -> bytes:
    """Bytes ``first … last`` (inclusive) of ``url``, retrying a cut-off transfer."""

    def fetch() -> bytes:
        with _urlopen(url, headers={"Range": f"bytes={first}-{last}"}) as response:
            data = response.read()
        if len(data) != last - first + 1:
            raise ConnectionError(f"{url}: got {len(data)} bytes of {first}-{last}")
        return data

    return _retrying(fetch)


class JsonlLines:
    """The lines of a JSONL file or URL, read as a stream; counts the bytes read.

    Use as a context manager; iterating yields raw lines (bytes). Stopping
    early leaves the rest of the file unread (and, over HTTP, undownloaded).
    """

    def __init__(self, source: str) -> None:
        """``source`` is an ``http(s)://`` URL or a local path."""
        self.source = source
        self.bytes_read = 0
        self._stream: Any = None

    def __enter__(self) -> JsonlLines:
        """Open the stream."""
        if self.source.startswith(("http://", "https://")):
            self._stream = _retrying(lambda: _urlopen(self.source))
        else:
            self._stream = open(self.source, "rb")  # closed in __exit__
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the stream."""
        self._stream.close()

    def __iter__(self) -> Iterator[bytes]:
        """Yield each line, as bytes, including its newline."""
        for line in self._stream:
            self.bytes_read += len(line)
            yield line
