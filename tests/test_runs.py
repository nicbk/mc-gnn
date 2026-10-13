from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from mcgnn import runs


@dataclass(frozen=True)
class _Cfg:
    lr: float = 3e-4
    layers: tuple[int, ...] = (1, 2)
    path: Path = Path("a/b")


def test_canonical_json_is_order_independent_and_normalised():
    assert runs.canonical_json({"b": 1, "a": (1, 2)}) == '{"a":[1,2],"b":1}'
    assert runs.canonical_json(_Cfg()) == '{"layers":[1,2],"lr":0.0003,"path":"a/b"}'


def test_canonical_json_rejects_non_finite():
    with pytest.raises(ValueError, match="non-finite"):
        runs.canonical_json({"x": float("nan")})


def test_cache_key_is_stable_and_sensitive_to_every_input():
    base = runs.cache_key("train", _Cfg(), "tree1", "up1")
    assert base == runs.cache_key("train", _Cfg(), "tree1", "up1")
    assert base != runs.cache_key("train", replace(_Cfg(), lr=1e-3), "tree1", "up1")
    assert base != runs.cache_key("train", _Cfg(), "tree2", "up1")
    assert base != runs.cache_key("train", _Cfg(), "tree1", "up2")
    assert base != runs.cache_key("extract", _Cfg(), "tree1", "up1")


def test_code_tree_hash_changes_with_source(tmp_path: Path):
    (tmp_path / "m.py").write_text("x = 1\n")
    first = runs.code_tree_hash(tmp_path)
    (tmp_path / "m.py").write_text("x = 2\n")
    assert runs.code_tree_hash(tmp_path) != first


def test_record_round_trip(tmp_path: Path):
    assert runs.read_record(tmp_path) is None
    runs.write_record(tmp_path, {"status": "complete", "config": _Cfg()})
    rec = runs.read_record(tmp_path)
    assert rec is not None
    assert rec["status"] == "complete"
    assert rec["config"]["layers"] == [1, 2]


def test_stage_code_hash_follows_imports_only(tmp_path: Path):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "sub" / "__init__.py").write_text("")
    (pkg / "stage.py").write_text("from pkg.sub import helper\nimport numpy\n")
    (pkg / "sub" / "helper.py").write_text("x = 1\n")
    (pkg / "unrelated.py").write_text("y = 1\n")
    first = runs.stage_code_hash("pkg.stage", pkg)

    (pkg / "unrelated.py").write_text("y = 2\n")
    assert runs.stage_code_hash("pkg.stage", pkg) == first

    (pkg / "sub" / "helper.py").write_text("x = 2\n")
    assert runs.stage_code_hash("pkg.stage", pkg) != first


def test_stage_sources_refuse_a_missing_module(tmp_path: Path):
    # A missing file must not silently change the hash (and so the cache key).
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "stage.py").write_text("from pkg.data import gamewam\n")
    with pytest.raises(ModuleNotFoundError, match=r"pkg\.data"):
        runs.stage_sources("pkg.stage", pkg)

    # A namespace package (no __init__.py) defines no names: the submodule must exist.
    (pkg / "data").mkdir()
    with pytest.raises(ModuleNotFoundError, match=r"pkg\.data\.gamewam"):
        runs.stage_sources("pkg.stage", pkg)
    (pkg / "data" / "gamewam.py").write_text("")
    assert pkg / "data" / "gamewam.py" in runs.stage_sources("pkg.stage", pkg)


def test_stage_sources_allow_names_defined_in_a_module(tmp_path: Path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "helper.py").write_text("CONSTANT = 1\n")
    (pkg / "stage.py").write_text("from pkg.helper import CONSTANT\n")
    assert runs.stage_sources("pkg.stage", pkg) == sorted(
        [pkg / "__init__.py", pkg / "helper.py", pkg / "stage.py"]
    )


def test_real_stage_sources():
    # Editing the policy must not invalidate cached features, but must retrain.
    import mcgnn

    root = Path(mcgnn.__file__).parent
    extract = {p.relative_to(root).as_posix() for p in runs.stage_sources("mcgnn.stages.extract")}
    train = {p.relative_to(root).as_posix() for p in runs.stage_sources("mcgnn.stages.train")}
    assert {"features/encoders.py", "actions.py", "configs/extract.py", "__init__.py"} <= extract
    assert "policy.py" not in extract
    assert "configs/train.py" not in extract  # a training tweak must not re-extract
    assert {"policy.py", "configs/train.py", "features/quantize.py"} <= train
    assert "stages/extract.py" not in train  # training reads extract's files, not its code


def test_split_is_by_player():
    from mcgnn.data.gamewam import Clip, is_validation, player_of

    def clip(name: str) -> Clip:
        return Clip(split="10xx", episode_index=0, event_key="e", raw_file_name=name, length=96)

    a = clip("data_10.0_gimpy-jade-panda-f153ac423f61-20220416-133812")
    b = clip("data_10.0_gimpy-jade-panda-a6a2fe256fa2-20220414-080629")  # same player
    c = clip("data_6.10_Player333-de096861b0b6-20210830-131217")
    assert player_of(a) == player_of(b) == "gimpy-jade-panda"
    assert player_of(c) == "Player333"
    assert is_validation(a, 0.5) == is_validation(b, 0.5)
    with pytest.raises(ValueError, match="unrecognised"):
        player_of(clip("something-else"))
