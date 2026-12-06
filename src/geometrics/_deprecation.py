"""Deprecation helpers for renamed arguments, values and result keys.

Every alias registered through these helpers warns with a
:class:`~geometrics.GeometricsDeprecationWarning` naming its replacement and the release
that removes it (:data:`REMOVAL_VERSION`). Each alias is also tagged
``# REMOVED IN <version>`` at its definition, so the removal is a grep-and-delete, and
tests/test_deprecation.py fails the release that reaches the tag with the alias still in
place. The 0.2.2 renames were removed in 0.2.3; no alias is registered now.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Any, ParamSpec, TypeVar, cast

from geometrics._warnings import GeometricsDeprecationWarning, find_stack_level

__all__ = [
    "REMOVAL_VERSION",
    "DeprecatedKeyDict",
    "renamed_kwargs",
    "renamed_value",
    "warn_deprecated",
]

#: The release that deletes the registered aliases. When adding an alias, set this to the
#: release after the next one and tag the alias with it (a test checks the two agree).
REMOVAL_VERSION = "0.2.4"

P = ParamSpec("P")
R = TypeVar("R")


def warn_deprecated(message: str) -> None:
    """Emit a deprecation warning attributed to the user's line."""
    warnings.warn(
        f"{message} The old spelling will be removed in geometrics {REMOVAL_VERSION}.",
        GeometricsDeprecationWarning,
        stacklevel=find_stack_level(),
    )


def renamed_kwargs(**renames: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Accept deprecated keyword names (``old=new`` pairs) for one release.

    The decorated function's signature shows only the new names (to ``inspect``,
    quartodoc and type checkers); an old name is moved onto its new one with a warning.
    Passing both raises :class:`TypeError`, as a duplicated keyword would.
    """

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        name = getattr(fn, "__name__", "function")

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            mutable = cast("dict[str, Any]", kwargs)
            for old, new in renames.items():
                if old not in mutable:
                    continue
                if new in mutable:
                    raise TypeError(
                        f"{name}() got both {old}= (deprecated) and {new}=; "
                        f"pass only {new}="
                    )
                warn_deprecated(f"{name}: {old}= is deprecated; use {new}= instead.")
                mutable[new] = mutable.pop(old)
            return fn(*args, **kwargs)

        wrapper.__deprecated_kwargs__ = dict(renames)  # type: ignore[attr-defined]
        return wrapper

    return decorate


def renamed_value(
    value: Any, aliases: Mapping[str, str], *, arg: str, func: str
) -> Any:
    """Map a deprecated option value onto its new spelling, with a warning."""
    if isinstance(value, str) and value in aliases:
        new = aliases[value]
        warn_deprecated(
            f"{func}: {arg}={value!r} is deprecated; use {arg}={new!r} instead."
        )
        return new
    return value


class DeprecatedKeyDict(dict[str, Any]):
    """A ``dict`` that still answers to renamed keys, warning when one is read."""

    def __init__(
        self,
        data: Mapping[str, Any] | Iterable[tuple[str, Any]] = (),
        *,
        aliases: Mapping[str, str],
        owner: str,
    ) -> None:
        super().__init__(data)
        self._aliases = dict(aliases)
        self._owner = owner

    def _resolve(self, key: object) -> object:
        if (
            isinstance(key, str)
            and key in self._aliases
            and not super().__contains__(key)
        ):
            new = self._aliases[key]
            warn_deprecated(
                f"{self._owner}[{key!r}] is deprecated; use [{new!r}] instead."
            )
            return new
        return key

    def __getitem__(self, key: str) -> Any:
        return super().__getitem__(cast(str, self._resolve(key)))

    def __contains__(self, key: object) -> bool:
        return super().__contains__(self._resolve(key))

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        return super().get(cast(str, self._resolve(key)), default)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuild_deprecated_key_dict,
            (dict(self), self._aliases, self._owner),
        )


def _rebuild_deprecated_key_dict(
    data: dict[str, Any], aliases: dict[str, str], owner: str
) -> DeprecatedKeyDict:
    return DeprecatedKeyDict(data, aliases=aliases, owner=owner)
