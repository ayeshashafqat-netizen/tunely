import pytest

from tunely import Choice, Fixed, GridSearch, IntUniform, LogUniform, RandomSearch
from tunely.spec import config_hash, flatten, merge


def test_grid_product_nested():
    g = GridSearch({
        "chunker": {"chunk_size": [256, 512], "chunk_overlap": 32},
        "retriever": ["bm25", "dense", "hybrid"],
        "top_k": [3, 5, 8],
    })
    assert len(g) == 18
    assert all(c["chunker"]["chunk_overlap"] == 32 for c in g)


def test_hundreds_of_configs_in_a_few_lines():
    g = GridSearch({"a": list(range(10)), "b": list(range(10)), "c": [1, 2]})
    r = RandomSearch({"lr": LogUniform(1e-5, 1e-3), "r": [8, 16, 32]}, n=100, seed=1)
    assert len(g + r) == 300


def test_fixed_and_literal_lists():
    g = GridSearch({"target_modules": Fixed(["q_proj", "v_proj"]), "x": [1, 2]})
    assert len(g) == 2 and g[0]["target_modules"] == ["q_proj", "v_proj"]
    g2 = GridSearch({"target_modules": [["q_proj"], ["q_proj", "v_proj"]]})
    assert [c["target_modules"] for c in g2] == [["q_proj"], ["q_proj", "v_proj"]]


def test_alternatives_can_be_nested_spaces():
    g = GridSearch({"reranker": [None, {"model": ["a", "b"], "top_n": 3}]})
    assert len(g) == 3


def test_ranges():
    with pytest.raises(TypeError):
        GridSearch({"lr": LogUniform(1e-5, 1e-3)})
    assert len(GridSearch({"k": IntUniform(1, 4)})) == 4
    r = RandomSearch({"lr": LogUniform(1e-5, 1e-3), "c": Choice("x", "y")}, n=30, seed=0)
    assert all(1e-5 <= c["lr"] <= 1e-3 for c in r)
    assert RandomSearch({"lr": LogUniform(1e-5, 1e-3)}, n=5, seed=3).to_list() == \
        RandomSearch({"lr": LogUniform(1e-5, 1e-3)}, n=5, seed=3).to_list()


def test_duplicates_removed_and_hash_stable():
    g = GridSearch({"a": [1, 1, 2]})
    assert len(g) == 2
    assert config_hash({"a": 1, "b": {"c": 2}}) == config_hash({"b": {"c": 2}, "a": 1})


def test_leaves_flatten_merge():
    g = GridSearch({"lora": {"r": [8, 16]}, "lr": [1e-4, 2e-4], "trainer": "sft"})
    assert set(g.leaves()) == {"lora.r", "lr"}
    assert flatten({"a": {"b": 1}, "c": 2}) == {"a.b": 1, "c": 2}
    assert merge({"lora": {"r": 8, "alpha": 16}}, {"lora.r": 32}) == {"lora": {"r": 32, "alpha": 16}}
