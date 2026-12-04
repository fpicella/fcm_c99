#!/bin/bash
# Builds FFTW 3.3.10 (double precision, OpenMP + threads, static and shared, optionally MPI) in a user folder,
# for hosts without the FFTW development package. No root needed.
# Usage: ./build_fftw.sh [prefix] [mpi]     e.g.  ./build_fftw.sh $HOME/opt/fftw      or   ./build_fftw.sh $HOME/opt/fftw mpi
# Then:  make FFTW_DIR=$HOME/opt/fftw     (or  FFTW_DIR=$HOME/opt/fftw cmake ..)
set -e
prefix=${1:-$HOME/opt/fftw}; mpi=${2:-}
work=$(mktemp -d); cd "$work"
src=fftw-3.3.10.tar.gz
if [ -f "$HOME/$src" ]; then cp "$HOME/$src" .; else wget -q https://www.fftw.org/$src || curl -sO https://www.fftw.org/$src; fi
tar xzf $src && cd fftw-3.3.10
opts="--prefix=$prefix --enable-openmp --enable-threads --enable-shared --enable-static --enable-sse2 --enable-avx --enable-avx2 --with-pic"
[ "$mpi" = "mpi" ] && opts="$opts --enable-mpi"
./configure $opts > configure.log
make -j"$(nproc)" > make.log
make install > install.log
echo "FFTW installed in $prefix (build folder $work can be deleted)"
