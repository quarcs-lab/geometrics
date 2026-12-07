"""Markdown-safe helpers for turning numbers into plain-language phrases.

These are deliberately small and deterministic so the interpretation strings can be
snapshot-tested by asserting on stable substrings.
"""

from __future__ import annotations

import math

__all__ = [
    "direction_word",
    "effects_significance_sentence",
    "fmt_num",
    "is_significant",
    "join_names",
    "level_phrase",
    "sign_word",
    "significance_across_sentence",
    "significance_phrase",
    "split_by_significance",
    "z_pvalue",
]


def fmt_num(value: float, digits: int = 3) -> str:
    """Format a number compactly, guarding against NaN / infinities.

    Parameters
    ----------
    value
        The number to format.
    digits
        Significant digits (passed to the ``g`` format).

    Returns
    -------
    str
        e.g. ``"6.41"``, or ``"NaN"`` / ``"infinite"`` for non-finite input.
    """
    x = float(value)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "infinite"
    return f"{x:.{digits}g}"


def sign_word(value: float) -> str:
    """Return ``"positive"``, ``"negative"`` or ``"essentially zero"`` for ``value``."""
    x = float(value)
    if math.isnan(x) or x == 0.0:
        return "essentially zero"
    return "positive" if x > 0 else "negative"


def direction_word(value: float) -> str:
    """Return ``"higher"`` / ``"lower"`` / ``"unchanged"`` for the sign of ``value``."""
    x = float(value)
    if math.isnan(x) or x == 0.0:
        return "unchanged"
    return "higher" if x > 0 else "lower"


def is_significant(p_value: float, level: float = 0.05) -> bool:
    """Return ``True`` if ``p_value`` is below ``level`` (default 5%)."""
    p = float(p_value)
    return (not math.isnan(p)) and p < level


def significance_phrase(p_value: float) -> str:
    """Translate a p-value into a conventional significance phrase.

    Parameters
    ----------
    p_value
        Two-sided p-value.

    Returns
    -------
    str
        ``"statistically significant at the 1%/5%/10% level"`` or
        ``"not statistically significant at conventional levels"``.
    """
    p = float(p_value)
    if math.isnan(p):
        return "of undetermined significance"
    if p < 0.01:
        return "statistically significant at the 1% level"
    if p < 0.05:
        return "statistically significant at the 5% level"
    if p < 0.10:
        return "statistically significant at the 10% level"
    return "not statistically significant at conventional levels"


def z_pvalue(est: float, se: float) -> float:
    """Two-sided normal p-value of ``est / se`` (``nan`` for a non-positive ``se``)."""
    est, se = float(est), float(se)
    if not (math.isfinite(est) and math.isfinite(se)) or se <= 0.0:
        return float("nan")
    z = abs(est / se)
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))


def level_phrase(alpha: float) -> str:
    """Return ``"the 10% level"`` for ``alpha=0.10`` (``"the 5% level"`` for 0.05)."""
    return f"the {round(100.0 * float(alpha), 6):g}% level"


def join_names(names: list[str]) -> str:
    """Join names as ``"A"``, ``"A and B"`` or ``"A, B and C"``."""
    names = [str(n) for n in names]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def split_by_significance(
    items: list[tuple[str, float, float]], alpha: float
) -> tuple[list[str], list[str]]:
    """Split ``(name, estimate, se)`` items into significant and not at ``alpha``.

    Items whose z p-value is undetermined (non-finite estimate or non-positive SE)
    are left out of both lists.
    """
    significant: list[str] = []
    not_significant: list[str] = []
    for name, est, se in items:
        p = z_pvalue(est, se)
        if math.isnan(p):
            continue
        (significant if p < float(alpha) else not_significant).append(str(name))
    return significant, not_significant


def significance_across_sentence(
    subject: str,
    items: list[tuple[str, float, float]],
    alpha: float,
    *,
    prep: str = "in",
    noun: str = "specifications",
) -> str:
    """Say in which of several fits one estimate is significant at ``alpha``.

    For example: "At the 10% level, the indirect effect is significant in 2 of the 4
    spatial columns (Model 3 and Model 4) and not in Model 1 and Model 2." Returns
    ``""`` when no item has a determinate p-value.
    """
    sig, nsig = split_by_significance(items, alpha)
    n = len(sig) + len(nsig)
    if n == 0:
        return ""
    lead = f"At {level_phrase(alpha)}, {subject}"
    if not nsig:
        if n == 1:
            return f"{lead} is significant {prep} {sig[0]}."
        return f"{lead} is significant {prep} all {n} {noun}."
    if not sig:
        if n == 1:
            return f"{lead} is not significant {prep} {nsig[0]}."
        return f"{lead} is not significant {prep} any of the {n} {noun}."
    return (
        f"{lead} is significant {prep} {len(sig)} of the {n} {noun} "
        f"({join_names(sig)}) and not {prep} {join_names(nsig)}."
    )


def effects_significance_sentence(
    items: list[tuple[str, float, float]],
    alpha: float,
    *,
    noun: str = "effect",
    context: str = "",
) -> str:
    """Say which of one fit's effects are significant at ``alpha``.

    For example: "At the 5% level, the direct and total effects are significant; the
    indirect (spillover) effect is not." A ``context`` ("**x**") is named after the
    level ("At the 5% level, for **x**, ..."). Returns ``""`` when no item has a
    determinate p-value.
    """
    sig, nsig = split_by_significance(items, alpha)
    if not sig and not nsig:
        return ""
    lead = f"At {level_phrase(alpha)}" + (f", for {context}" if context else "")

    def _noun(names: list[str]) -> str:
        return f"{noun}s" if len(names) > 1 else noun

    if not nsig:
        both = "both" if len(sig) == 2 else "all"
        return f"{lead}, the {join_names(sig)} {_noun(sig)} " + (
            f"are {both} significant." if len(sig) > 1 else "is significant."
        )
    if not sig:
        if len(nsig) == 1:
            return f"{lead}, the {nsig[0]} {noun} is not significant."
        if len(nsig) == 2:
            return (
                f"{lead}, neither the {nsig[0]} nor the {nsig[1]} {noun} is "
                "significant."
            )
        return f"{lead}, none of the {join_names(nsig)} {noun}s is significant."
    verb_sig = "are" if len(sig) > 1 else "is"
    verb_not = "are" if len(nsig) > 1 else "is"
    return (
        f"{lead}, the {join_names(sig)} {_noun(sig)} {verb_sig} significant; the "
        f"{join_names(nsig)} {_noun(nsig)} {verb_not} not."
    )
