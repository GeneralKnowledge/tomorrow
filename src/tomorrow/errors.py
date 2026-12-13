"""Exceptions raised by the forecast ledger."""


class LedgerError(Exception):
    """Base class for ledger errors."""


class ValidationError(LedgerError):
    """A record is malformed (bad probabilities, unknown outcome, naive datetime...)."""


class LeakageError(LedgerError):
    """A forecast would use information that was not available when it was issued."""


class NotFoundError(LedgerError):
    """A referenced question or forecast does not exist."""


class ConflictError(LedgerError):
    """A record clashes with one already in the ledger (duplicate id, second resolution...)."""
