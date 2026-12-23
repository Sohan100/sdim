# Shot files

The reader and writer are in the private module `sdim._shots`. The names and this format are not
public yet.

At $q = 2$ the formats `01`, `b8`, `r8`, `hits`, `dets` and `ptb64` are Stim's, byte for byte, with
no header. The readers refuse a set bit past the last column of a `b8` record, which Stim ignores.

At $q > 2$ a file starts with one line, with the fields in this order:

    sdim-shots 1 q=3 format=dets columns=4

`1` is the version of the format. A reader refuses a file whose format or number of columns differs
from what it was asked for, and any value of $q$ or more. It takes $q$ from the header with
`dimension=None`.

## Examples at q = 3

Two shots of three detectors and one observable, `0 2 0 1` and `0 0 0 0`. Each row below shows the
bytes after the header line.

| format | layout | bytes |
|---|---|---|
| `01` | residues with commas | `0,2,0,1\n0,0,0,0\n` |
| `hits` | `index:value` of each nonzero | `1:2,3:1\n\n` |
| `dets` | Stim's names with a value | `shot D1:2 L0:1\nshot\n` |
| `b8` | 1, 2 or 4 bytes per residue, little-endian | `00 02 00 01 00 00 00 00` |
| `r8` | Stim's zero runs, each nonzero's value after its run | `01 02 01 01 00 04` |

`ptb64` holds 64 shots at a time. For each column it has one little-endian `uint64` per bit of
$q - 1$, low bit first. With two columns, shot 0 equal to `2 1`, shot 1 equal to `1 0` and the other
shots zero, the four words are 2, 1, 1, 0.

## Two files put together

In the text formats the second header is an error. In the binary formats it is an error when its
bytes break the rows or are not residues. That is not certain: at $q > 115$ with one byte per value,
a header whose length is a multiple of the number of columns reads as data.
