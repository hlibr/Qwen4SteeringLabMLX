"""Shared error type that the HTTP layer renders as an OpenAI-style error."""

from __future__ import annotations


class APIError(Exception):
    def __init__(
        self,
        message: str,
        status_code: int = 400,
        *,
        type_: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.type = type_
        self.param = param
        self.code = code

    def to_dict(self) -> dict:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }
