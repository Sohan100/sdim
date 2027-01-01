"""
PTX to C, for the instructions that the kernels of sdim use, so that the tests can run the PTX file that sdim ships.

Each kernel becomes a function of its arguments and the number of a work item, as in native/src/gpu/device.hpp. Anything that
this file does not know raises an error, so a new instruction needs a line here. The meaning of each one is that of "Parallel
Thread Execution ISA" (docs.nvidia.com/cuda/parallel-thread-execution), chapters 9.7.1 to 9.7.15.

    python tests/gpu/ptx_to_c.py sdim/_gpu_ptx/events.ptx > events.c
"""

import re
import sys

_HEAD = """#include <stdint.h>
#include <string.h>
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
typedef uint8_t b8; typedef uint16_t b16;
typedef int32_t s32; typedef int64_t s64; typedef uint32_t b32; typedef uint64_t b64;
enum { NTID = 256 };
#define SHL(T, x, n) ((n) >= 8 * sizeof(T) ? (T)0 : (T)((x) << (n)))
#define SHR(T, x, n) ((n) >= 8 * sizeof(T) ? (T)0 : (T)((x) >> (n)))
"""
_COMPARE = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_SPECIAL = {"%ctaid.x": "(u32)(item / NTID)", "%ntid.x": "(u32)NTID", "%tid.x": "(u32)(item % NTID)"}


def _statement(op: str, args: list, parameters: set) -> str:
    """One instruction as a C statement."""
    def value(text):
        text = text.strip()
        if text in _SPECIAL:
            return _SPECIAL[text]
        if text.startswith("%"):
            return text[1:]
        if text in parameters:
            return "(u64)args"
        if not re.fullmatch(r"-?\d+", text):
            raise ValueError(f"unknown operand {text}")
        return f"((u64){text}{'u' if text[0] != '-' else ''}ll)" if text != "-9223372036854775808" else "((u64)1 << 63)"

    def address(text):
        base, _, offset = text.strip()[1:-1].partition("+")
        if not text.strip().startswith("[") or offset and not re.fullmatch(r"-?\d+", offset):
            raise ValueError(f"unknown address {text}")
        return f"({value(base)} + (s64){offset or 0})"

    name, *kinds = op.split(".")
    kind = kinds[-1] if kinds else ""
    if name in ("ld", "st"):
        if [k for k in kinds[:-1] if k not in ("global", "param", "volatile")]:
            raise ValueError(f"unknown instruction {op}")
        if name == "st":
            return f"__atomic_store_n(({kind}*){address(args[0])}, ({kind}){value(args[1])}, __ATOMIC_RELAXED);"
        return f"{value(args[0])} = __atomic_load_n(({kind}*){address(args[1])}, __ATOMIC_RELAXED);"
    if name == "atom" and kinds[0] == "global":
        to, at, *rest = value(args[0]), f"({kind}*){address(args[1])}", *map(value, args[2:])
        if kinds[1:-1] == ["cas"]:
            return f"{{ {kind} old = ({kind}){rest[0]}; __atomic_compare_exchange_n({at}, &old, ({kind}){rest[1]}, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED); {to} = old; }}"
        if kinds[1:-1] == ["min"]:
            return (f"{{ {kind} old = __atomic_load_n({at}, __ATOMIC_RELAXED); while (({kind}){rest[0]} < old && !__atomic_compare_exchange_n"
                    f"({at}, &old, ({kind}){rest[0]}, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)); {to} = old; }}")
        if kinds[1:-1] in (["xor"], ["add"], ["or"], ["and"]):
            return f"{to} = __atomic_fetch_{kinds[1]}({at}, ({kind}){rest[0]}, __ATOMIC_RELAXED);"
        raise ValueError(f"unknown instruction {op}")
    if op == "mov.b64":
        # A pair of 32-bit registers, low half first. The halves and the
        # full register belong to distinct register classes.
        pair = r"\{%(r\d+),\s*%(r\d+)\}"
        operands = ",".join(args)
        if split := re.fullmatch(pair + r",\s*%(rd\d+)", operands):
            return f"{{ {split[1]} = (u32){split[3]}; {split[2]} = (u32)({split[3]} >> 32); }}"
        if join := re.fullmatch(r"%(rd\d+),\s*" + pair, operands):
            return f"{join[1]} = (u64){join[2]} | ((u64){join[3]} << 32);"
    to, *v = map(value, args)
    if op == "shf.l.wrap.b32":
        return f"{to} = (u32)((((u64){v[1]} << 32) | (u32){v[0]}) >> (32 - ({v[2]} & 31)));"
    if name == "mov" and kind == "pred":
        return f"{to} = !!{v[0]};"
    if name == "mov" and kind in ("b32", "u32", "b64", "u64") or name == "cvta" and "global" in kinds:
        return f"{to} = {v[0]};"
    if name == "cvt" and len(kinds) == 2:
        return f"{to} = ({kinds[0]})({kinds[1]}){v[0]};"
    if name == "setp" and len(kinds) == 2 and kinds[0] in _COMPARE:
        return f"{to} = ({kind}){v[0]} {_COMPARE[kinds[0]]} ({kind}){v[1]};"
    if name == "selp":
        return f"{to} = {v[2]} ? ({kind}){v[0]} : ({kind}){v[1]};"
    if name in ("and", "or", "xor", "not") and kind == "pred":
        if name == "not":
            return f"{to} = !{v[0]};"
        return f"{to} = !!{v[0]} {dict(zip(('and', 'or', 'xor'), '&|^'))[name]} !!{v[1]};"
    if len(kinds) == 2 and name == "mul" and kinds[0] == "wide" and kind in ("s32", "u32"):
        wide = kind[0] + "64"
        return f"{to} = (u64)(({wide})({kind}){v[0]} * ({wide})({kind}){v[1]});"
    if len(kinds) == 2 and kinds[0] == "hi" and name == "mul" and kind == "u64":
        return f"{to} = (u64)(((unsigned __int128)(u64){v[0]} * (u64){v[1]}) >> 64);"
    if len(kinds) == 2 and kinds[0] == "lo" and name in ("mul", "mad"):
        kind = "u" + kind[1:]       # the low half has no sign
        return f"{to} = ({kind})(({kind}){v[0]} * ({kind}){v[1]}{f' + ({kind}){v[2]}' if name == 'mad' else ''});"
    if len(kinds) == 1:
        if name in ("add", "sub"):
            kind = "u" + kind[1:]
            return f"{to} = ({kind})(({kind}){v[0]} {'+' if name == 'add' else '-'} ({kind}){v[1]});"
        if name in ("and", "or", "xor"):
            return f"{to} = ({kind}){v[0]} {dict(zip(('and', 'or', 'xor'), '&|^'))[name]} ({kind}){v[1]};"
        if name == "not":
            return f"{to} = ({kind})~({kind}){v[0]};"
        if name == "popc" and kind in ("b32", "b64"):
            return f"{to} = (u32)__builtin_popcountll(({kind}){v[0]});"
        if name == "neg":
            return f"{to} = (u{kind[1:]})0 - (u{kind[1:]}){v[0]};"
        if name in ("shl", "shr") and (name == "shl" or kind[0] in "ub"):
            return f"{to} = {name.upper()}({kind}, ({kind}){v[0]}, (u32){v[1]});"
        if name in ("div", "rem"):
            return f"{to} = ({kind}){v[0]} {'/' if name == 'div' else '%'} ({kind}){v[1]};"
        if name in ("min", "max"):
            return f"{to} = ({kind}){v[0]} {'<' if name == 'min' else '>'} ({kind}){v[1]} ? ({kind}){v[0]} : ({kind}){v[1]};"
        if name == "bfe" and all(re.fullmatch(r"\d+", a.strip()) for a in args[2:]):
            first, bits, size = int(args[2]), int(args[3]), int(kind[1:])
            if 0 < bits < 64 and first + bits <= size:
                if kind[0] == "s":      # the highest bit of the field is its sign
                    return f"{to} = ({kind})((u{size}){v[0]} << {size - first - bits}) >> {size - bits};"
                return f"{to} = ({kind}){v[0]} >> {first} & {(1 << bits) - 1}ull;"
    raise ValueError(f"unknown instruction {op} {args}")


def translate(text: str) -> str:
    """The C source of a PTX module. The constant <kernel>_bytes has the size of the argument of a kernel."""
    text = re.sub(r"//.*", "", text)
    if not re.search(r"\.version \d+\.\d+\s+\.target sm_\d+\s+\.address_size 64", text):
        raise ValueError("this is not PTX of 64 bits")
    out = [_HEAD]
    kernels = re.findall(r"\.visible \.entry (\w+)\(\s*\.param \.align 8 \.b8 (\w+)\[(\d+)\]\s*\)\s*\{(.*?)^\}", text, re.S | re.M)
    if len(kernels) != text.count(".entry") or ".func" in text or not kernels:
        raise ValueError("a function has another form than those of sdim")
    for name, parameter, size, body in kernels:
        out.append(f"const u64 {name}_bytes = {size};")
        out.append(f"void {name}(const void* args, unsigned long long item) {{")
        for line in body.split("\n"):
            line = line.strip()
            if not line or line == '.pragma "nounroll";':
                continue
            if line in "{}":        # a block with registers of its own
                out.append("  " + line)
                continue
            if own := re.fullmatch(r"\.reg \.(b32|b64) %([a-z]+);", line):
                out.append(f"  {'u32' if own[1] == 'b32' else 'u64'} {own[2]};")
                continue
            if declared := re.fullmatch(r"\.reg \.(pred|b16|b32|b64)\s+%(\w+)<(\d+)>;", line):
                kind = {"pred": "int", "b16": "u16", "b32": "u32", "b64": "u64"}[declared[1]]
                out += [f"  {kind} {declared[2]}{i} = 0; (void){declared[2]}{i};" for i in range(1, int(declared[3]))]
                continue
            if label := re.fullmatch(r"\$(\w+):", line):
                out.append(f"{label[1]}:;")
                continue
            if half := re.fullmatch(r"\{ \.reg \.b16 tmp; mov\.b32 \{tmp, %(rs\d+)\}, %(r\d+); \}", line):
                out.append(f"  {half[1]} = (u16)({half[2]} >> 16);")
                continue
            made = re.fullmatch(r"(?:@(!?)%(p\d+)\s+)?([a-z][\w.]*)\s*(.*);", line)
            if not made:
                raise ValueError(f"unknown line {line}")
            negated, guard, op, rest = made.groups()
            if op in ("bra", "bra.uni"):
                done = f"goto {rest.strip()[1:]};"
            elif op == "ret":
                done = "return;"
            else:
                done = _statement(op, rest.split(","), {parameter})
            out.append("  " + (f"if ({'!' if negated else ''}{guard}) " if guard else "") + done)
        out.append("}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    with open(sys.argv[1], encoding="ascii") as file:
        print(translate(file.read()), end="")
