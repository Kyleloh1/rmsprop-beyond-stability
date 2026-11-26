"""Namespaced errors and precondition checks.

Every precondition in the package is checked with ``require`` rather than a
bare ``assert`` so that it survives ``python -O``. Error identifiers follow the
pattern ``rmsprop_dynamics:<area>:<Id>`` (the analog of MATLAB error IDs such as
``RmspropRankTwo:WrongConvention`` in the MATLAB codes of J. D. Mireles-James).
"""


class RmspropError(RuntimeError):
    """Error raised by a failed precondition or acceptance gate.

    Attributes
    ----------
    identifier : str
        Namespaced identifier, e.g. ``'rmsprop_dynamics:model:SpecHashMismatch'``.
    """

    def __init__(self, identifier, message):
        super().__init__(f"{identifier}: {message}")
        self.identifier = identifier


def require(condition, identifier, message):
    """Raise ``RmspropError(identifier, message)`` unless ``condition`` holds.

    Inputs
    ------
    condition : bool
        The precondition that must be true.
    identifier : str
        Namespaced error identifier ``'rmsprop_dynamics:<area>:<Id>'``.
    message : str
        Human-readable explanation of what was expected.

    Outputs
    -------
    None; raises ``RmspropError`` when the condition is false.
    """
    if not bool(condition):
        raise RmspropError(identifier, message)
