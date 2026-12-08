"""tempd: keep heavy functions warm in a temporary daemon so repeated runs are fast."""

from tempd.decorator import Batched, Tempd, tempd

__all__ = ["Batched", "Tempd", "tempd"]
