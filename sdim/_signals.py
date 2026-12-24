"""
Tells an error that a signal handler raised from the error a fallback expects.

A handler runs between any two steps of the main thread, also inside a `try` whose `except Exception`
means "do it the other way". What it raises (a TimeoutError of an alarm, say) is not about that
code and has to reach the caller, so such a clause starts with

    if raised_by_signal_handler(error):
        raise

KeyboardInterrupt needs no such line: `except Exception` does not catch it.
"""
import signal


def raised_by_signal_handler(error: BaseException) -> bool:
    """
    Whether a handler set with `signal.signal` is among the frames that `error` passed through. A
    handler written in C has no frame and is not seen.
    """
    codes = set()
    for number in signal.valid_signals():
        handler = signal.getsignal(number)
        for function in (handler, getattr(handler, "func", None), getattr(type(handler), "__call__", None)):
            code = getattr(getattr(function, "__func__", function), "__code__", None)
            if code is not None:
                codes.add(code)
    traceback = error.__traceback__
    while traceback is not None:
        if traceback.tb_frame.f_code in codes:
            return True
        traceback = traceback.tb_next
    return False
