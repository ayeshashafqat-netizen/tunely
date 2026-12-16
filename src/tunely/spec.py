"""Multi-config specification: grid and random search over nested option dicts.

    >>> from tunely import GridSearch, RandomSearch, LogUniform
    >>> rag = GridSearch({
    ...     "chunker": {"chunk_size": [256, 512], "chunk_overlap": 32},
    ...     "retriever": ["bm25", "dense", "hybrid"],
    ...     "top_k": [3, 5, 8],
    ... })
    >>> len(rag)
    18
    >>> fit = RandomSearch({"lr": LogUniform(1e-5, 1e-3), "lora": {"r": [8, 16, 32]}}, n=20, seed=0)
    >>> len(rag + fit)
    38

Rules:
  * In ``GridSearch`` every ``list`` (or ``Choice``) is a set of alternatives to
    expand; every other value is fixed. Wrap a literal list in ``Fixed([...])``,
    or give a list of lists to choose between literal lists.
  * In ``RandomSearch`` lists / ``Choice`` are sampled uniformly and
    ``Uniform`` / ``LogUniform`` / ``IntUniform`` ranges are sampled too.
  * Dicts nest freely; the expansion is the product across all leaves.
  * Config sets combine with ``+``.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Iterable, Iterator


# --------------------------------------------------------------------------- leaves


@dataclass(frozen=True)
class Fixed:
    """A value used as-is, even if it is a list."""

    value: Any


class Choice:
    """Explicit set of alternatives (equivalent to a plain list)."""

    def __init__(self, *options: Any):
        if len(options) == 1 and isinstance(options[0], (list, tuple)):
            options = tuple(options[0])
        if not options:
            raise ValueError("Choice needs at least one option")
        self.options = list(options)

    def __repr__(self) -> str:
        return f"Choice({self.options!r})"


class _Range:
    def sample(self, rng: random.Random) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def grid(self) -> list[Any]:
        raise TypeError(
            f"{self!r} is a continuous range and cannot be used in GridSearch; "
            "use RandomSearch, or give an explicit list of values"
        )


@dataclass(frozen=True)
class Uniform(_Range):
    low: float
    high: float

    def sample(self, rng: random.Random) -> float:
        return rng.uniform(self.low, self.high)


@dataclass(frozen=True)
class LogUniform(_Range):
    low: float
    high: float

    def __post_init__(self) -> None:
        if self.low <= 0 or self.high <= 0:
            raise ValueError("LogUniform bounds must be positive")

    def sample(self, rng: random.Random) -> float:
        return math.exp(rng.uniform(math.log(self.low), math.log(self.high)))


@dataclass(frozen=True)
class IntUniform(_Range):
    low: int
    high: int  # inclusive

    def sample(self, rng: random.Random) -> int:
        return rng.randint(self.low, self.high)

    def grid(self) -> list[int]:
        return list(range(self.low, self.high + 1))


# --------------------------------------------------------------------------- helpers


def config_hash(config: dict) -> str:
    """Stable short hash of a config (order-independent)."""
    blob = json.dumps(config, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def flatten(config: dict, prefix: str = "") -> dict[str, Any]:
    """``{"a": {"b": 1}}`` -> ``{"a.b": 1}``."""
    out: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


def set_path(config: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = config
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def merge(base: dict, overrides: dict) -> dict:
    """Deep-merge ``overrides`` into a copy of ``base``. Dotted keys are allowed."""
    out = copy.deepcopy(base)
    for key, value in (overrides or {}).items():
        if "." in key:
            set_path(out, key, copy.deepcopy(value))
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _is_alternatives(value: Any) -> bool:
    return isinstance(value, (list, Choice))


def _options(value: Any) -> list[Any]:
    return list(value.options) if isinstance(value, Choice) else list(value)


def _unwrap(value: Any) -> Any:
    if isinstance(value, Fixed):
        return copy.deepcopy(value.value)
    if isinstance(value, dict):
        return {k: _unwrap(v) for k, v in value.items()}
    return value


def _grid_expand(space: Any) -> list[Any]:
    """All concrete values a (possibly nested) grid node can take."""
    if isinstance(space, Fixed):
        return [copy.deepcopy(space.value)]
    if isinstance(space, _Range):
        return space.grid()
    if _is_alternatives(space):
        out: list[Any] = []
        for option in _options(space):
            if isinstance(option, list):  # a list inside a list of alternatives is a literal value
                out.append(copy.deepcopy(option))
            else:
                out.extend(_grid_expand(option))  # alternatives may themselves be nested spaces
        return out
    if isinstance(space, dict):
        keys = list(space)
        per_key = [_grid_expand(space[k]) for k in keys]
        return [dict(zip(keys, combo)) for combo in itertools.product(*per_key)]
    return [space]


def _sample(space: Any, rng: random.Random) -> Any:
    if isinstance(space, Fixed):
        return copy.deepcopy(space.value)
    if isinstance(space, _Range):
        return space.sample(rng)
    if _is_alternatives(space):
        option = rng.choice(_options(space))
        return copy.deepcopy(option) if isinstance(option, list) else _sample(option, rng)
    if isinstance(space, dict):
        return {k: _sample(v, rng) for k, v in space.items()}
    return space


def search_space_leaves(space: Any, prefix: str = "") -> dict[str, Any]:
    """Map dotted path -> leaf space (list / Choice / range) for every searchable leaf.

    The automation agent uses this to mutate configs within the user's space.
    """
    out: dict[str, Any] = {}
    if isinstance(space, dict):
        for key, value in space.items():
            out.update(search_space_leaves(value, f"{prefix}{key}."))
    elif _is_alternatives(space) or isinstance(space, _Range):
        out[prefix.rstrip(".")] = space
    return out


# --------------------------------------------------------------------------- config sets


class ConfigSet:
    """An ordered collection of concrete configs (dicts) plus the space(s) they came from."""

    def __init__(self, configs: Iterable[dict], spaces: list[dict] | None = None):
        seen: set[str] = set()
        self._configs: list[dict] = []
        for cfg in configs:
            cfg = _unwrap(cfg)
            h = config_hash(cfg)
            if h not in seen:  # duplicates would be pure wasted work
                seen.add(h)
                self._configs.append(cfg)
        self.spaces: list[dict] = spaces or []

    def __iter__(self) -> Iterator[dict]:
        return iter(copy.deepcopy(self._configs))

    def __len__(self) -> int:
        return len(self._configs)

    def __getitem__(self, idx: int) -> dict:
        return copy.deepcopy(self._configs[idx])

    def __add__(self, other: "ConfigSet | list[dict]") -> "ConfigSet":
        if isinstance(other, ConfigSet):
            return ConfigSet([*self._configs, *other._configs], [*self.spaces, *other.spaces])
        return ConfigSet([*self._configs, *other], self.spaces)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self)} configs)"

    def to_list(self) -> list[dict]:
        return list(self)

    def leaves(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for space in self.spaces:
            out.update(search_space_leaves(space))
        return out


class GridSearch(ConfigSet):
    """Cartesian product over every list / ``Choice`` in ``space``."""

    def __init__(self, space: dict):
        if not isinstance(space, dict):
            raise TypeError("GridSearch expects a dict")
        super().__init__(_grid_expand(space), [space])


class RandomSearch(ConfigSet):
    """``n`` random draws from ``space`` (duplicates removed, so may return fewer)."""

    def __init__(self, space: dict, n: int, seed: int | None = None):
        if not isinstance(space, dict):
            raise TypeError("RandomSearch expects a dict")
        rng = random.Random(seed)
        configs: list[dict] = []
        seen: set[str] = set()
        attempts = 0
        while len(configs) < n and attempts < n * 50:
            attempts += 1
            cfg = _unwrap(_sample(space, rng))
            h = config_hash(cfg)
            if h not in seen:
                seen.add(h)
                configs.append(cfg)
        super().__init__(configs, [space])


def as_config_set(configs: "ConfigSet | dict | Iterable[dict]") -> ConfigSet:
    if isinstance(configs, ConfigSet):
        return configs
    if isinstance(configs, dict):
        return ConfigSet([configs])
    return ConfigSet(list(configs))
