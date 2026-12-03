# nvfortran: unformatted direct-access records > 2 GiB are silently corrupted (iostat = 0)

## Summary

With nvfortran, unformatted direct-access files whose record length is larger than
2^31 bytes return wrong data on READ (zeros, data from other records, or garbage).
Every OPEN, WRITE and READ returns `iostat = 0`, so the program gets no error or warning.
The same program is correct with gfortran 14.3 on the same machine, and the same data
written with `access='stream'` and explicit 64-bit `POS=` is correct with every nvfortran
version we tested.

In 2021 NVIDIA stated that records > 2 GB are not supported
([forum thread](https://forums.developer.nvidia.com/t/can-nvfortran-handle-large-direct-access-i-o/191768),
FS#30769). At that time (nvfortran 21.7) the runtime raised error 219. Current versions
no longer raise an error; they return wrong data.

## Impact

This affects Quantum ESPRESSO (pw.x). It stores the wavefunctions of each k-point as one
record in a direct-access scratch file (`diropn`/`davcio` in `Modules/io_files.f90`).
This is the default for `nscf`/`bands` calculations. For large systems a record exceeds
2 GiB, and the saved wavefunctions of every k-point after the first one per pool come back
as zeros. Nothing is reported, and all post-processing based on the wavefunctions
(projected DOS, Wannier functions, ...) is wrong. QE computes the record length in 64-bit;
the problem is in the Fortran runtime. Other codes that use direct-access records > 2 GiB
are likely affected in the same way.

## Environment

- Platform: NVIDIA Grace Hopper (GH200), aarch64, `linuxarm64 target on aarch64 Linux -tp neoverse-v2`
- Compilers tested: nvfortran 24.3, 24.11, 26.5, 26.11 (all affected).
- Filesystem independent: same result on Lustre and in `/dev/shm`.

## Reproducer

Attached: `sd71990.f90` (standalone, no dependencies). It writes 3 records of N real64
words, where word i of record k holds `k*1e9 + i`, reads them back, and checks every word.
Wrong words are classified as zeros, data from another record, or garbage. It runs the
test with `access='direct'` and, for comparison, with `access='stream'` + `POS=`.
Exit status: 0 = pass, 1 = data corrupted, 2 = I/O error reported by the runtime.

Needs about 2.3 GB of memory and 7 GB of disk with the default N.

```console
nvfortran -O2 sd71990.f90 -o sd71990
./sd71990 285000000 both    # 2.28 GB records (> 2 GiB): direct access FAILS, stream OK
./sd71990 165000000 both    # 1.32 GB records (< 2 GiB): both OK
```

Usage: `./sd71990 [N=285000000] [direct|stream|both] [dir=.]`

## Observed results (N = 285000000, recl = 2,280,000,000 bytes)

### nvfortran 24.3g and 24.11 (identical output)

```
== access=direct
recl = 2280000000
rec 1: BAD  wrong=16564546 (zeros=16564545 other-record=0 garbage=1)  first bad word=268435455 (byte offset in record 2147483632)
rec 2: BAD  wrong=285000000 (zeros=268435455 other-record=0 garbage=16564545)  first bad word=1 (byte offset in record 0)
rec 3: BAD  wrong=285000000 (zeros=16564545 other-record=268435454 garbage=1)  first bad word=1 (byte offset in record 0)

== access=stream
rec 1: OK
rec 2: OK
rec 3: OK
RESULT: FAIL (data corrupted, but every iostat was 0)
```

Record 1 is correct only for its first 2^31 − 16 bytes; everything after ~2 GiB is lost.
Records 2 and 3 are wrong from the first word, and record 3 contains data of another record.

### nvfortran 26.5, 26.11

```
== access=direct
recl = 2280000000
rec 1: OK
rec 2: BAD  wrong=285000000 (zeros=285000000 other-record=0 garbage=0)  first bad word=1 (byte offset in record 0)
rec 3: BAD  wrong=285000000 (zeros=251870912 other-record=33129088 garbage=0)  first bad word=1 (byte offset in record 0)

== access=stream
rec 1: OK
rec 2: OK
rec 3: OK
RESULT: FAIL (data corrupted, but every iostat was 0)
```

Record 1 (entirely below 4 GiB) is now correct, but records 2 and 3 are not. Record 3
starts at byte 4,560,000,000 and contains 33,129,088 words (265,032,704 bytes) of another
record's data. 265,032,704 = 4,560,000,000 − 2^32, which suggests the file offset of a
record is truncated to 32 bits somewhere in the runtime.

### gfortran 14.3.0 (same machine)

All records correct for both direct and stream access.

## Expected behaviour

Either direct-access records > 2 GiB work correctly (as with gfortran, and as nvfortran
already does for stream access with 64-bit `POS=`), or OPEN/WRITE/READ return a nonzero
`iostat` / runtime error when the record length or file offset is not supported.
Silently returning wrong data is the main problem.

## Questions

1. Is this fixed, or planned to be fixed, in a newer release? We found no related entry in
   the 26.9 and 26.11 release notes.
2. If large records stay unsupported, can the runtime at least report an error again?

## Links

Corresponding issue in QuantumESPRESSO gitlab: https://gitlab.com/QEF/q-e/-/work_items/913
