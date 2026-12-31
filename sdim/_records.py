"""
The dataclasses that sdim loads at its start, without `dataclasses`.

Importing `dataclasses` and letting it compile the methods of a class costs a new process a few
milliseconds, so these classes write `__init__` themselves, take `__repr__` and `__eq__` from
closures here, and are marked with `_as_dataclass`. They are dataclasses all the same: `is_dataclass`,
`fields`, `asdict`, `astuple`, `replace`, `__match_args__` and a subclass that is a dataclass
work as before. The attributes that only the `dataclasses` module can make are made by it when
somebody first asks for them.
"""

import reprlib
import sys
from typing import TYPE_CHECKING

# (class, attribute) -> the value dataclasses made. setdefault is atomic, so threads that ask at the
# same time get one object, and no lock can be held across a fork or an interrupted import.
_MADE = {}


class _FromDataclasses:
    """A class attribute of a `_as_dataclass` class that `make` builds at its first use."""

    def __init__(self, cls: type, name: str, make):
        self.cls, self.name, self.make = cls, name, make

    def __get__(self, obj, owner=None):
        key = (self.cls, self.name)
        value = _MADE.get(key)
        if value is None:
            value = _MADE.setdefault(key, self.make(self.cls))
        # Kept on the class that was marked, where later reads find the plain attribute.
        setattr(self.cls, self.name, value)
        if self.name == "__replace__":
            return value.__get__(obj, owner)
        return value


class _Factory:
    """The default that a written __init__ shows for a field with a default_factory, as dataclass's shows."""

    def __repr__(self) -> str:
        return "<factory>"


_FACTORY = _Factory()


def _as_dataclass_at_run_time(*, init: bool = True, repr: bool = True, eq: bool = True, frozen: bool = False,
                              factories: dict = None):
    """
    What `@dataclass(init=init, repr=repr, eq=eq, frozen=frozen)` leaves on a class that writes its
    methods itself. The first four are only what `__dataclass_params__` then holds, apart from the methods
    of `_frozen`, and `factories` maps each field with a default_factory to it.
    """
    def decorate(cls):
        annotations = dict(cls.__annotations__)
        # The defaults as they are now, which is when dataclass would read them.
        defaults = {name: getattr(cls, name) for name in annotations if hasattr(cls, name)}
        base = next((b for b in cls.__mro__[1:] if "__dataclass_fields__" in b.__dict__), None)
        inherited = base.__match_args__ if base is not None else ()

        def make_fields(cls):
            import dataclasses
            namespace = dict(defaults, __module__=cls.__module__, __doc__=".", __annotations__=annotations)
            for name, factory in (factories or {}).items():
                namespace[name] = dataclasses.field(default_factory=factory)
            template = dataclasses.dataclass(init=False, repr=False, eq=False, frozen=frozen)(type(cls.__name__, (), namespace))
            fields = {} if base is None else dict(base.__dataclass_fields__)
            fields.update(template.__dataclass_fields__)
            return fields

        def make_params(cls):
            import dataclasses
            empty = type(cls.__name__, (), {"__module__": cls.__module__, "__doc__": "."})
            return dataclasses.dataclass(init=init, repr=repr, eq=eq, frozen=frozen)(empty).__dataclass_params__

        cls.__dataclass_fields__ = _FromDataclasses(cls, "__dataclass_fields__", make_fields)
        cls.__dataclass_params__ = _FromDataclasses(cls, "__dataclass_params__", make_params)
        if sys.version_info >= (3, 13):
            def make_replace(cls):
                import dataclasses
                return dataclasses._replace

            cls.__replace__ = _FromDataclasses(cls, "__replace__", make_replace)
        cls.__match_args__ = inherited + tuple(name for name in annotations if name not in inherited)
        if frozen:
            _frozen(cls, tuple(annotations))
        return cls
    return decorate


def _frozen(cls: type, names: tuple) -> None:
    """The __setattr__ and __delattr__ of @dataclass(frozen=True), for a class without a dataclass above it."""
    def __setattr__(self, name, value):
        if type(self) is cls or name in names:
            from dataclasses import FrozenInstanceError
            raise FrozenInstanceError(f"cannot assign to field {name!r}")
        super(cls, self).__setattr__(name, value)

    def __delattr__(self, name):
        if type(self) is cls or name in names:
            from dataclasses import FrozenInstanceError
            raise FrozenInstanceError(f"cannot delete field {name!r}")
        super(cls, self).__delattr__(name)

    for method in (__setattr__, __delattr__):
        method.__qualname__ = f"{cls.__qualname__}.{method.__name__}"
        setattr(cls, method.__name__, method)


# Type checkers have to see dataclasses: the package ships py.typed.
if TYPE_CHECKING:
    from dataclasses import dataclass as _as_dataclass
else:
    _as_dataclass = _as_dataclass_at_run_time


# The __repr__ and __eq__ that @dataclass would make for a class and its fields.
def _dataclass_repr(qualname: str, names: tuple, generated: bool = False):
    """
    The __repr__ of @dataclass: Class(field=value!r, ...), and '...' for a recursive one.

    With `generated`, pprint takes it for a __repr__ that dataclass made and breaks a long one into
    one field per line.
    """
    def __repr__(self):
        return f"{self.__class__.__qualname__}(" + ", ".join(
            [f"{name}={getattr(self, name)!r}" for name in names]) + ")"
    __repr__.__qualname__ = f"{qualname}.__repr__"
    return _whole_repr(__repr__, generated)


def _whole_repr(__repr__, generated: bool = True):
    """The __repr__ of `_dataclass_repr` from one that is written out, for a class that a model has many of."""
    qualname = __repr__.__qualname__
    if generated:
        __repr__.__qualname__ = "__create_fn__.<locals>.__repr__"
    wrapped = reprlib.recursive_repr()(__repr__)
    wrapped.__wrapped__ = __repr__        # pprint asks for it; recursive_repr sets it from 3.13 on
    wrapped.__qualname__ = qualname
    return wrapped


if sys.version_info >= (3, 13):
    def _dataclass_eq(qualname: str, names: tuple):
        """The __eq__ of @dataclass from Python 3.13: self is other, else self.f == other.f and ... in order."""
        def __eq__(self, other):
            if self is other:
                return True
            if other.__class__ is self.__class__:
                result = True
                for name in names:
                    result = getattr(self, name) == getattr(other, name)
                    if not result:
                        return result
                return result
            return NotImplemented
        __eq__.__qualname__ = f"{qualname}.__eq__"
        return __eq__
else:
    def _dataclass_eq(qualname: str, names: tuple):
        """The __eq__ of @dataclass before Python 3.13: the tuples of the fields compared."""
        def __eq__(self, other):
            if other.__class__ is self.__class__:
                return tuple([getattr(self, name) for name in names]) == tuple([getattr(other, name) for name in names])
            return NotImplemented
        __eq__.__qualname__ = f"{qualname}.__eq__"
        return __eq__
