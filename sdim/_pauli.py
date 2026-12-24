"""Pauli strings with phases, as `_regions` and `_flows` take and return them."""

from __future__ import annotations

from .gatedata import parse_pauli_product

__all__ = ["Pauli"]


class Pauli:
    """
    The operator w^phase W(u) with W(x, z) = w^(x z / 2) X^x Z^z on each qudit, w = exp(2 pi i / q).

    At q = 2, W(1, 1) is Y and a phase of 1 is a minus sign.

    Attributes:
        dimension (int): The prime q.
        factors (dict[int, tuple[int, int]]): {qudit: (x, z)} for the qudits it acts on.
        phase (int): The exponent of w, mod q.
    """

    __slots__ = ("dimension", "factors", "phase")

    def __init__(self, factors=None, dimension: int = 2, phase: int = 0):
        """
        Args:
            factors (str or dict, optional): A product such as "X0*Z1^2" (see
                `sdim.gatedata.parse_pauli_product`), with an optional leading "-" at q = 2 or
                "w^k*" at any q, "I" or "" for the identity, or a dict {qudit: (x, z)}.
            dimension (int): The qudit dimension q.
            phase (int): Added to the phase of the text.
        """
        q = int(dimension)
        if isinstance(factors, str):
            text = factors.strip()
            if text.startswith("-"):
                if q != 2:
                    raise ValueError("a leading '-' is a phase at q = 2 only; write w^k* for w^k")
                phase += 1
                text = text[1:]
            text = text.lstrip("+").strip()
            if text.startswith("w^"):
                power, _, text = text[2:].partition("*")
                phase += int(power)
            factors = {}
            if text.strip() not in ("", "I"):
                product = parse_pauli_product(text, q)
                phase += int(product.negated)
                factors = {qudit: (x, z) for qudit, x, z in product.factors}
        self.dimension = q
        self.factors = {int(k): (x % q, z % q) for k, (x, z) in sorted((factors or {}).items())
                        if x % q or z % q}
        self.phase = phase % q

    def __eq__(self, other):
        if not isinstance(other, Pauli):
            return NotImplemented
        return (self.dimension, self.phase, self.factors) == (other.dimension, other.phase, other.factors)

    def __hash__(self):
        return hash((self.dimension, self.phase, tuple(self.factors.items())))

    def __str__(self) -> str:
        parts = []
        if self.phase and self.dimension > 2:
            parts.append(f"w^{self.phase}")

        def factor(letter, qudit, power):
            parts.append(f"{letter}{qudit}" if power == 1 else f"{letter}{qudit}^{power}")

        for qudit, (x, z) in self.factors.items():
            if x == z:
                factor("Y", qudit, x)
                continue
            if x:
                factor("X", qudit, x)
            if z:
                factor("Z", qudit, z)
        sign = "-" if self.phase and self.dimension == 2 else ""
        return sign + ("*".join(parts) or "I")

    def __repr__(self) -> str:
        return f"Pauli({str(self)!r}, {self.dimension})"
