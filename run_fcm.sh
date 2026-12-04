#!/bin/bash
# Usage: ./run_fcm.sh <input file> [threads] [mpi ranks]
# Starts one run in the background (nohup, survives logout), resuming from <out>/state.npz if present
# (run it again after a crash or reboot; a finished run exits at once). Log: <input file without .in>.log
inp=$1; th=${2:-4}; np=${3:-1}
[ -f "$inp" ] || { echo "no input file '$inp'"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
bin=${FCM_BIN:-$here/build/fcm_slab}                      # FCM_BIN=... picks another binary
[ "$np" -gt 1 ] && [ -z "$FCM_BIN" ] && [ -x "$here/build/fcm_slab_mpi" ] && bin=$here/build/fcm_slab_mpi
[ -x "$bin" ] || bin=$here/build/fcm_slab_portable
[ -x "$bin" ] || { echo "build first (see README.md and BUILD_PORTABLE.md)"; exit 1; }
cd "$(dirname "$inp")"; inp=$(basename "$inp")           # relative 'out' folders live next to the input file
log=${inp%.in}.log
export OMP_NUM_THREADS=$th
unset DISPLAY; export HWLOC_COMPONENTS=-gl   # stops hwloc printing 'Authorization required' once per MPI rank
if [ "$np" -gt 1 ]; then
  bind=none; [ "$th" = 1 ] && bind=core          # one rank per core: bind; hybrid ranks x threads: let threads float
  nohup mpirun -np $np --bind-to $bind -x HWLOC_COMPONENTS -x OMP_NUM_THREADS $bin "$inp" resume=1 threads=$th >> "$log" 2>&1 &
else
  nohup $bin "$inp" resume=1 threads=$th >> "$log" 2>&1 &
fi
echo "started $inp on $np rank(s) x $th threads (pid $!), log $log"
