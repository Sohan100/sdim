# Shot files

The reader and writer are in the private module `sdim._shots`. The names and this format are not
public yet.

At $q = 2$ the formats `01`, `b8`, `r8`, `hits`, `dets` and `ptb64` are Stim's, byte for byte, with
no header. As Stim does, the readers ignore the bits past the last column of a `b8` record.

At $q > 2$ a file starts with one line, with the fields in this order, and ends with one that counts
its shots in 20 digits:

    sdim-shots 1 q=3 format=dets columns=4
    ...
    sdim-end rows=00000000000000000002

`1` is the version of the format. A reader refuses a file whose format or number of columns differs
from what it was asked for, any value of $q$ or more, a file without its end line and a file whose
number of shots differs from that line. So a file that was cut off fails, and so do two files put
together. A writer only counts, so it can write shot by shot. A reader takes $q$ from the header with
`dimension=None`.

## Examples at q = 3

Two shots of three detectors and one observable, `0 2 0 1` and `0 0 0 0`. Each row below shows the
bytes between the two lines.

| format | layout | bytes |
|---|---|---|
| `01` | residues with commas | `0,2,0,1\n0,0,0,0\n` |
| `hits` | `index=value` of each nonzero | `1=2,3=1\n\n` |
| `dets` | Stim's names with a value, as `detect` writes them | `shot D1=2 L0=1\nshot\n` |
| `b8` | 1, 2 or 4 bytes per residue, little-endian | `00 02 00 01 00 00 00 00` |
| `r8` | Stim's zero runs, each nonzero's value after its run | `01 02 01 01 00 04` |

`ptb64` holds 64 shots at a time. For each column it has one little-endian `uint64` per bit of
$q - 1$, low bit first. With two columns, shot 0 equal to `2 1`, shot 1 equal to `1 0` and the other
shots zero, the four words are 2, 1, 1, 0.
