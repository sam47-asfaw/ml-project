"""Errors raised by the project."""


class ScorePredictorError(Exception):
    """Base class, so callers can catch every error this project raises."""


class InvalidStudentError(ScorePredictorError):
    """The student's details are missing something or out of range."""


class ModelNotTrainedError(ScorePredictorError):
    """There is no saved model to predict with."""
