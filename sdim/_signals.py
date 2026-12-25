"""
Tells an error that a signal handler raised from the error a fallback expects.

A handler runs between any two steps of the main thread, also inside a `try` whose `except Exception`
means "do it the other way". What it raises (a TimeoutError of an alarm, say) is not about that
code and has to reach the caller, so such a clause starts with

    if raised_by_signal_handler(error):
        raise

KeyboardInterrupt needs no such line: `except Exception` does not catch it.
"""
import _signal      # built in. To import signal reads a file, which can fail for the same reason as what is looked at here.
from gc import get_referents


def raised_by_signal_handler(error: BaseException) -> bool:
    """
    Whether a handler set with `signal.signal` is among the frames that `error` passed through. A
    handler written in C has no frame and is not seen.
    """
    codes = set()
    for number in _signal.valid_signals():
        handler = _signal.getsignal(number)
        for function in (handler, getattr(handler, "func", None), getattr(type(handler), "__call__", None)):
            code = getattr(getattr(function, "__func__", function), "__code__", None)
            if code is not None:
                codes.add(code)
    # Also the errors that `error` was made from: numba raises a SystemError from what a handler raised. Not its
    # context, which is also whatever the caller of sdim is handling at the time.
    left, seen = [error], set()
    while left:
        error = left.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        traceback = error.__traceback__
        while traceback is not None:
            if traceback.tb_frame.f_code in codes:
                return True
            traceback = traceback.tb_next
        left.append(error.__cause__)
    return False


def interrupt_behind(error: BaseException):
    """
    The interrupt that `error` stands for, or None. A function compiled by numba that a signal handler
    interrupts can raise a SystemError whose cause is what the handler raised, or another such SystemError.
    """
    if type(error) is not SystemError:
        return None
    cause = error.__cause__
    while type(cause) is SystemError and cause.__cause__ is not None:
        cause = cause.__cause__
    if cause is not None and (isinstance(cause, KeyboardInterrupt) or raised_by_signal_handler(cause)):
        return cause
    return None


def whole_tuple(result):
    """
    `result`, the plain tuple or None that a function compiled by numba returned to Python.

    When a signal handler raises while numba builds the tuple, numba can drop what was raised and return
    the tuple with items missing, and to read a missing item ends the process. Such a tuple raises
    KeyboardInterrupt here, whatever the handler had raised, since that is lost.
    """
    if result is not None and len(get_referents(result)) != len(result):      # a missing item has no referent
        raise KeyboardInterrupt
    return result


def call_for_tuple(kernel, *args) -> tuple:
    """
    `whole_tuple(kernel(*args))`, with the SystemError that numba makes of a signal handler's error turned
    back into that error.
    """
    try:
        result = kernel(*args)
    except SystemError as caught:
        interrupt = interrupt_behind(caught)
        if interrupt is None:
            raise
        raise interrupt from None
    return whole_tuple(result)
