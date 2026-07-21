"""Typed failures exposed by the application layer."""


class PaperAgentError(Exception):
    """Base application error."""


class ConfigurationError(PaperAgentError):
    """Configuration or required credential is invalid."""


class DocumentNotFoundError(PaperAgentError):
    """A requested document does not exist or is deleted."""


class PdfParsingError(PaperAgentError):
    """The PDF could not be parsed into usable text."""


class IndexingError(PaperAgentError):
    """One or more search indexes could not be updated."""


class StructuredOutputError(PaperAgentError):
    """An LLM response did not satisfy its target schema."""


class EvidenceInsufficientError(PaperAgentError):
    """Retrieved evidence cannot support a grounded answer."""


class UnsupportedBackendError(PaperAgentError):
    """The configured backend has no production adapter."""


class TransientToolError(PaperAgentError):
    """A tool failed in a way that may succeed after retrying."""

