"""Namespaced errors and precondition checks.

Preconditions use ``require`` rather than ``assert`` so that they survive ``python -O``. Error
identifiers have the form ``rmsprop_dynamics:<area>:<Id>``.
"""


class RmspropError(RuntimeError):
    """Error of a failed precondition or acceptance gate; ``identifier`` holds its namespaced id."""

    def __init__(self, identifier, message):
        super().__init__(f"{identifier}: {message}")
        self.identifier = identifier


def require(condition, identifier, message):
    """Raise ``RmspropError(identifier, message)`` unless ``condition`` holds."""
    if not bool(condition):
        raise RmspropError(identifier, message)
