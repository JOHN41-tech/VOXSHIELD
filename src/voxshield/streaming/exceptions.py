"""Typed errors for streaming input and lifecycle handling."""


class StreamingError(Exception):
    """Base class for recoverable or operational streaming errors."""


class ChunkValidationError(StreamingError):
    """A chunk violates the internal streaming contract."""


class DuplicateChunkError(StreamingError):
    """A sequence number was received more than once."""


class StreamDiscontinuityError(StreamingError):
    """A gap or unexpected source change interrupted the timeline."""


class InvalidStateTransitionError(StreamingError):
    """A stream lifecycle transition is not permitted."""


class QueueFullError(StreamingError):
    """A bounded inference queue cannot accept another window."""
