# Binary snapshot and record formats

All numerical fields use little-endian byte order unless marked as ASCII.
IDs and model labels are UTF-8, with no special handling for a leading U+FEFF.
Version 1 records have three distinct rotation tags so readers can reject unknown
transforms. Treat snapshots as data from a trusted source and verify the expected
model when loading them. CRC-32 detects accidental damage. It provides no
authentication, confidentiality or protection against deliberate modification.

## Single vector

| Offset | Type | Meaning |
| --- | --- | --- |
| 0 | uint8 | 0x54 for AmbianceCLI dense, 0x48 for signed Hadamard, 0x4D for mixed |
| 1 | uint8 | 2 or 4 bits per coordinate |
| 2 | uint16 | Number of dimensions d |
| 4 | uint32 | Rotation seed |
| 8 | float64 | Nonnegative finite original L2 norm |
| 16 | bytes | Exactly ceil(d × bits / 8) packed bytes |

Codes are stored most significant first. Unused low bits of the last byte are
zero. The zero vector has norm zero and its score is always zero. Per-record
model identity and checksums are the responsibility of the containing store.

The original dense rotation uses xoshiro128**, Box–Muller Gaussian samples and
row-wise modified Gram–Schmidt. The signed Hadamard rotation uses the same
seed expansion, consuming one uniform sample per sign in coordinate order.
For each of three passes, multiply by −1 when the sample is below 0.5 and +1
otherwise, then apply a normalized Walsh–Hadamard transform in natural order.
For all three modes, normalize before rotation, multiply by sqrt(d), and quantize
using the fixed Gaussian lookup tables in src/codec.ts. Equality at a decision
boundary selects the lower code. Changes to these conventions need a new tag.

### Mixed rotation introduced in 0.3

Only d = 384, 768 and 1,536 are valid. Set m = d / 3. As in Hadamard mode,
generate 3d signs using the seeded generator once, in pass-major order. In
each of three rounds multiply by the next d signs. Run the unscaled natural
Walsh–Hadamard butterflies independently in three contiguous m-length blocks.
For each i in [0, m), take a, b and c from i, i + m and i + 2m. Compute
p = (2 / 3) × (a + b + c), then replace the triple with
(a − p, b − p, c − p) × (1 / sqrt(m)). Use float64 throughout.

The cross-block operation is the reflection I − (2/3)11ᵀ. It acts on a
separate axis from the normalized butterflies, so the two operations commute
and their product is self-inverse. Invert the three rounds in reverse order,
applying the matching sign vector after each butterfly and reflection.
The mixed tag distinguishes this operation from older dense codes at the
same width. Older readers reject it. Record lengths and CRC rules are unchanged.

## Snapshot v1

| Offset | Type | Meaning |
| --- | --- | --- |
| 0 | ASCII | AVX1 |
| 4 | uint16 | Dimensions |
| 6 | uint8 | Bits |
| 7 | uint8 | Rotation, 0 dense, 1 Hadamard, 2 mixed |
| 8 | uint32 | Seed |
| 12 | uint32 | Row count |
| 16 | uint32 | Model label length in bytes, 0–65,535 |
| 20 | variable | Model label, followed by rows in insertion order |
| Last 4 bytes | uint32 | IEEE CRC-32 over all preceding bytes |

Each row contains a uint16 byte count, a nonempty ID of that many bytes,
then one complete vector record. Readers reject duplicate IDs, invalid UTF-8,
unknown profiles, inconsistent row headers, incorrect lengths and trailing bytes.
The serialized size limit is 2³² − 1 bytes. Runtime memory limits may be lower.
Decoders copy packed codes into index memory.

## Snapshot v2

Snapshot v2 is the default starting in 0.4. The fixed header matches v1 except
for the ASCII magic `AVX2` and bit 7 of byte 7. The lower seven bits still
hold the rotation tag. A set bit 7 means the original IDs are exactly
the consecutive decimal strings `"0"`, `"1"`, and so on, in insertion
order. The reader reconstructs them from row positions. Otherwise each
row starts with the same ID length and UTF-8 bytes as v1. The magic values
identify file formats and are independent of the CPU instruction set.

After the optional ID, each row contains its original float64 norm
followed by the packed coordinates. Dimensions, seed, bit width and
rotation are defined once in the snapshot header. Saving preserves the
norm and packed bytes exactly. The CRC-32 footer covers the preceding
bytes in either format. Single-vector exchange records retain their own
profiles.

Use `index.toBytes({ format: 'avx1' })` for older readers. Both formats
can be streamed with `index.writeSnapshot(write, options)`. The callback
receives owned chunks of at most 1 MiB in order. Write synchronously and
propagate I/O errors. A failed sink can leave a partial file. When
replacing a file, write to a temporary path and rename it on success.

## In-memory layout and scoring in 0.2

Both snapshot formats load into the same representation. Loading transposes groups of 16 records
into a contiguous code buffer and computes a correction for each nonzero row.
If the selected codebook centroids are cᵢ, the decoded direction has length
sqrt(Σ cᵢ² / d). Divide the raw unit-query dot estimate by that length and
clamp to [−1, 1]. The stored original norm is separate and still used for
reconstruction. Zero vectors score zero. The inverse length, slot positions
and search backend are never serialized. Reopening an old snapshot preserves
the codes, but corrected scores can change ranking and threshold behavior.
