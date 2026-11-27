"""Application error hierarchy.

Every error carries a stable machine-readable `code` and a `user_message` that is safe to show in the
UI. Internal details go in the exception message and the logs, never in `user_message`.
"""

from __future__ import annotations


class AppError(Exception):
    code = "app_error"
    default_user_message = "Something went wrong. Please try again."

    def __init__(self, message: str = "", *, user_message: str | None = None) -> None:
        super().__init__(message or self.default_user_message)
        self.user_message = user_message or self.default_user_message


class InvalidInputError(AppError):
    code = "invalid_input"
    default_user_message = "Some of the information provided is not valid."


class NotFoundError(AppError):
    """Raised for missing resources AND for resources owned by another student.

    Returning the same error in both cases avoids revealing that another student's resource exists.
    """

    code = "not_found"
    default_user_message = "That item could not be found."


class ConflictError(AppError):
    code = "conflict"
    default_user_message = "That item already exists."


class AuthenticationError(AppError):
    code = "authentication_failed"
    default_user_message = "Invalid email or password."


class AccountLockedError(AuthenticationError):
    code = "account_locked"
    default_user_message = "Too many failed sign-in attempts. Please try again later."


class PermissionDeniedError(AppError):
    code = "permission_denied"
    default_user_message = "You do not have access to that."


class DatabaseUnavailableError(AppError):
    code = "database_unavailable"
    default_user_message = "The database is not reachable right now. Please try again shortly."