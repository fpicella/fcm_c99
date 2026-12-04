# Builds without cmake, portable binaries and MPI

## Plain Makefile
```
make                              # OpenMP-only build/fcm_slab, FFTW and zlib from the system, tuned for this CPU
make FFTW_DIR=$HOME/opt/fftw      # FFTW installed in a user folder (./build_fftw.sh $HOME/opt/fftw)
make CC=clang                     # another C99 compiler (clang needs libomp for OpenMP)
make OPENMP=0                     # single-threaded build/fcm_slab_serial, without OpenMP and fftw3_omp
```
If FFTW is a shared library in a user folder, add its path to the binary:
`make FFTW_DIR=$HOME/opt/fftw LDIR="-L$HOME/opt/fftw/lib -Wl,-rpath,$HOME/opt/fftw/lib"`.

## One portable binary for a group of machines
A binary built on the host with the oldest glibc, with FFTW, zlib and libgomp linked
statically, runs on every host with the same or a newer glibc (for instance Ubuntu 20.04 to 24.04)
from a shared home directory. No cmake, MPI or root access is needed on the other hosts.
```
make STATIC=1                     # -> build/fcm_slab_portable (generic x86-64; FFTW picks AVX/AVX2 at run time)
ldd build/fcm_slab_portable       # should list only libc, libm (and linux-vdso / ld-linux)
```
If the static FFTW libraries (`libfftw3.a`, `libfftw3_omp.a`) are missing, build FFTW in a user folder
first (`build_fftw.sh` downloads fftw-3.3.10 from fftw.org, or uses `$HOME/fftw-3.3.10.tar.gz`):
```
./build_fftw.sh $HOME/opt/fftw
make STATIC=1 FFTW_DIR=$HOME/opt/fftw
```

Quick check on each host (about a minute):
```
./build/fcm_slab_portable examples/slab_small.in out=check_$(hostname) T=5 threads=8
```
It must end with a `done: ... s/step` line.

## MPI + OpenMP
```
./build_fftw.sh $HOME/opt/fftw mpi
make MPI=1 FFTW_DIR=$HOME/opt/fftw          # -> build/fcm_slab_mpi (FFTW linked statically)
mpirun -np <ranks> build/fcm_slab_mpi run.in threads=<t>
```
The grid is split along x over the ranks; the number of ranks must not exceed the number of x planes,
and `zsym = 1` (the default) is required.

## Long runs
```
./run_fcm.sh <run>.in <threads> [ranks]     # nohup, resumes from <out>/state.npz, log <run>.log
```
Run it again after a crash or reboot: it resumes from the last checkpoint (written at every snapshot);
a finished run exits at once. One run per machine with as many threads as physical cores is usually
the most efficient. Progress: `tail -n 2 <run>.log`.
