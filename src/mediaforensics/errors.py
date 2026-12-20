"""Exceptions with an HTTP status attached, shared by the CLI and the API."""

from __future__ import annotations


class AnalysisError(Exception):
    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidImageError(AnalysisError):
    status_code = 400


class UnsupportedFormatError(AnalysisError):
    status_code = 415


class FileTooLargeError(AnalysisError):
    status_code = 413


class ModelUnavailableError(AnalysisError):
    status_code = 503


class MissingExtraError(AnalysisError):
    """The file's media type needs an optional extra that is not installed."""

    status_code = 501
