"""Namespaced errors and precondition checks.

Preconditions use ``require`` rather than ``assert`` so that they survive ``python -O``. Error
identifiers have the form ``rmsprop_dynamics:<area>:<Id>``.
"""


class RmspropError(RuntimeError):
    """Exception raised when a precondition or an acceptance test of a solver fails.

    The attribute ``identifier`` holds the string 'rmsprop_dynamics:<area>:<Id>', so that callers
    and tests can tell errors apart without reading the message.
    """

    def __init__(self, identifier, message):
        """Store ``identifier`` and form the text '<identifier>: <message>'."""
        super().__init__(f"{identifier}: {message}")
        self.identifier = identifier


def require(condition, identifier, message):
    """Raise ``RmspropError(identifier, message)`` if ``condition`` is false; otherwise do nothing."""
    if not bool(condition):
        raise RmspropError(identifier, message)
