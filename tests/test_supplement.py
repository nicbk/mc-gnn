from mcgnn.configs.prepare import PrepareConfig
from mcgnn.configs.supplement import SupplementConfig
from mcgnn.data.gamewam import Clip
from mcgnn.stages.supplement import _wait_seconds, select


def _clip(i: int, event: str) -> Clip:
    return Clip("7xx", i, event, f"data_7.6_player{i % 5}-abcdefabcdef-20220101-000000", 96)


def test_select_adds_only_unselected_family_clips():
    index = [
        _clip(0, "kill_entity:sheep"),  # target: in the base selection
        _clip(1, "kill_entity:cow"),
        _clip(2, "kill_entity:zombie"),
        _clip(3, "craft_item:stick"),
        _clip(4, "pickup:dirt"),
    ]
    cfg = SupplementConfig(base=PrepareConfig(n_family_extra=1, seed=0))
    added = select(index, cfg)
    assert {c.event_key for c in added} <= {"kill_entity:cow", "kill_entity:zombie"}
    assert all(c.episode_index != 0 for c in added)  # never repeats a base clip
    from mcgnn.data.gamewam import select_clips

    base = {c.clip_id for c in select_clips(index, 1, 0)}
    assert {c.clip_id for c in added} == {
        c.clip_id for c in index if c.event_key.startswith("kill_entity:") and c.clip_id not in base
    }


def test_wait_seconds_reads_the_rate_limit_header():
    assert _wait_seconds({"RateLimit": '"resolvers";r=0;t=42'}, 0) == 43.0
    assert _wait_seconds({"Retry-After": "7"}, 0) == 7.0
    assert _wait_seconds({}, 3) == 8.0


class _Response:
    def __init__(self, status: int, content: bytes = b"", headers: dict | None = None):
        self.status_code, self.content, self.headers = status, content, headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_download_retries_server_errors_and_drops_token_on_redirect(tmp_path, monkeypatch):
    import huggingface_hub

    from mcgnn.stages import supplement

    replies = [
        _Response(504),
        _Response(429, headers={"RateLimit": '"resolvers";r=0;t=0'}),
        _Response(302, headers={"Location": "https://cdn.example/file"}),
        _Response(200, b"data"),
    ]
    calls: list[tuple[str, dict]] = []

    class _Session:
        def get(self, url, headers=None, **kwargs):
            calls.append((url, headers or {}))
            return replies.pop(0)

    monkeypatch.setattr(huggingface_hub, "get_session", lambda: _Session())
    monkeypatch.setattr(supplement.time, "sleep", lambda s: None)
    dest = tmp_path / "a" / "b.parquet"
    supplement._download("https://huggingface.co/x/resolve/r/b.parquet", dest, "tok")
    assert dest.read_bytes() == b"data"
    assert calls[0][1] == {"Authorization": "Bearer tok"}
    assert calls[-1] == ("https://cdn.example/file", {})  # no token sent to the storage host
