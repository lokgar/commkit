"""Logging of the CommKit library: :data:`logger` and :func:`set_log_level`.

Importing commkit installs no log handler.  Call :func:`set_log_level` to show
commkit's own diagnostics (with a console handler when nothing else would
print them), or configure ``logging`` in your application as usual.
"""

import logging
import sys

__all__ = ["logger", "set_log_level"]


class _ColorFormatter(logging.Formatter):
    """Custom logging formatter providing ANSI-colored output based on log levels.

    This formatter enhances readability by using distinct colors for different
    severities (e.g., Cyan for DEBUG, Red for ERROR).
    """

    GREY = "\x1b[38;20m"
    CYAN = "\x1b[36;20m"
    GREEN = "\x1b[32;20m"
    YELLOW = "\x1b[33;20m"
    RED = "\x1b[31;20m"
    BOLD_RED = "\x1b[31;1m"
    RESET = "\x1b[0m"
    FORMAT = "%(asctime)s [%(levelname)s] [%(name)s/%(filename)s] %(message)s"

    LEVEL_COLORS = {
        logging.DEBUG: CYAN,
        logging.INFO: GREEN,
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: BOLD_RED,
    }

    def __init__(self, color: bool = True) -> None:
        super().__init__()
        # Without color (a file or pipe), the plain format: escape codes
        # would litter the log.
        self._formatters = {
            lvl: logging.Formatter(
                f"{code}{self.FORMAT}{self.RESET}" if color else self.FORMAT,
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            for lvl, code in self.LEVEL_COLORS.items()
        }
        self._default_formatter = logging.Formatter(
            f"{self.RESET}{self.FORMAT}{self.RESET}" if color else self.FORMAT,
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record with ANSI color codes.

        Parameters
        ----------
        record : logging.LogRecord
            The log record containing the message and metadata.

        Returns
        -------
        str
            The formatted log message with embedded ANSI escape sequences.
        """
        formatter = self._formatters.get(record.levelno, self._default_formatter)
        return formatter.format(record)


# The package logger.  No handler is installed at import: the library never
# configures logging for the application.  Without any logging configuration,
# Python's last-resort handler still prints WARNING and above to stderr, so
# warnings stay visible; INFO/DEBUG diagnostics appear once the application
# configures logging or calls ``set_log_level``.
logger = logging.getLogger("commkit")

_LEVEL_NAMES = frozendict(
    {
        "CRITICAL": logging.CRITICAL,
        "FATAL": logging.FATAL,
        "ERROR": logging.ERROR,
        "WARN": logging.WARNING,
        "WARNING": logging.WARNING,
        "INFO": logging.INFO,
        "DEBUG": logging.DEBUG,
        "NOTSET": logging.NOTSET,
    }
)


def set_log_level(level: int | str) -> None:
    """Show commkit's log messages at ``level`` and above.

    Sets the level of the ``commkit`` logger.  When neither that logger nor
    the root logger has a handler (nothing would print the messages), it
    also attaches a console handler on stdout, colored on a terminal or in
    Jupyter, so calling this function is all a notebook needs to see
    commkit's diagnostics.  An application's logging configuration (root
    handlers, files, pytest's ``caplog``) is left as it is: the messages
    propagate to it.  Importing commkit never configures logging.

    Parameters
    ----------
    level : int or str
        A standard logging level, e.g. ``logging.DEBUG`` or ``"INFO"``.

    Raises
    ------
    TypeError
        If ``level`` is neither an int nor a str.
    ValueError
        On an unknown level name.
    """
    if isinstance(level, str):
        resolved = _LEVEL_NAMES.get(level.upper())
        if resolved is None:
            raise ValueError(
                f"set_log_level(): unknown level {level!r}; expected one of "
                f"{sorted(_LEVEL_NAMES)}."
            )
        level = resolved
    elif isinstance(level, bool) or not isinstance(level, int):
        raise TypeError(
            f"set_log_level(): level must be a logging level int or str, got {level!r}."
        )
    logger.setLevel(level)
    if not logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler(sys.stdout)
        color = sys.stdout.isatty() or "ipykernel" in sys.modules
        handler.setFormatter(_ColorFormatter(color=color))
        logger.addHandler(handler)
