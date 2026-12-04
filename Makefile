# Plain Makefile (for hosts without cmake). Same code as the cmake build.
#   make                          OpenMP-only build, FFTW and zlib from the system, tuned for this CPU
#   make FFTW_DIR=$HOME/opt/fftw  FFTW installed in a user folder (see build_fftw.sh)
#   make CC=clang                 another C99 compiler
#   make OPENMP=0                 single-threaded build (no OpenMP, no fftw3_omp)
#   make MPI=1 FFTW_DIR=...       MPI + OpenMP build build/fcm_slab_mpi (needs mpicc and FFTW built with MPI,
#                                 ./build_fftw.sh <prefix> mpi); FFTW is linked statically
#   make STATIC=1                 portable binary build/fcm_slab_portable: FFTW, zlib, libgcc and libgomp linked
#                                 statically, generic x86-64 code; runs on any host with the same or newer glibc
#                                 (build it on the oldest one)
ifeq ($(origin CC),default)
  CC = gcc
endif
MPI      ?= 0
STATIC   ?= 0
OPENMP   ?= 1
FFTW_DIR ?=
INC = -Isrc
ifneq ($(FFTW_DIR),)
  INC += -isystem $(FFTW_DIR)/include
  LDIR = -L$(FFTW_DIR)/lib
endif
WARN = -std=c99 -pedantic -Wall
# no contraction of a*b+c into fused multiply-adds: gcc and clang give the same results to the last bit
FP = -ffp-contract=off
SRC =src/main.c src/fcm.c src/wall.c src/npz.c src/rng.c src/util.c
FFTWLIBS = -lfftw3_omp -lfftw3
OMPFLAG = -fopenmp
SUFFIX =
ifeq ($(OPENMP),0)
  FFTWLIBS = -lfftw3
  OMPFLAG =
  WARN += -Wno-unknown-pragmas
  SUFFIX = _serial
endif
DEFS =
ifeq ($(MPI),1)
  CC = mpicc
  SRC += src/fcm_mpi.c
  DEFS = -DFCM_USE_MPI
  FFTWLIBS := -lfftw3_mpi $(FFTWLIBS)
endif
ifeq ($(STATIC),1)
  OPT = -O3 -mtune=generic
  BIN = build/fcm_slab_portable
  OBJDIR = build/obj_static
  ifeq ($(OPENMP),0)
    GOMP =
  else
    GOMP := $(shell $(CC) -print-file-name=libgomp.a)
  endif
  LINK = $(LDIR) -Wl,-Bstatic $(FFTWLIBS) -lz -Wl,-Bdynamic $(GOMP) -static-libgcc -lpthread -ldl -lm
else ifeq ($(MPI),1)
  # MPI build: FFTW linked statically, so the binary runs on any host with the same Open MPI and a recent glibc
  OPT = -O3 -mtune=generic
  BIN = build/fcm_slab_mpi
  OBJDIR = build/obj_mpi
  LINK = $(OMPFLAG) $(LDIR) -Wl,-Bstatic $(FFTWLIBS) -Wl,-Bdynamic -lz -lm
else
  OPT = -O3 -march=native
  BIN = build/fcm_slab$(SUFFIX)
  OBJDIR = build/obj$(SUFFIX)
  LINK = $(OMPFLAG) $(LDIR) $(FFTWLIBS) -lz -lm
endif
OBJ = $(patsubst src/%.c,$(OBJDIR)/%.o,$(SRC))

$(BIN): $(OBJ)
	$(CC) $(OBJ) -o $@ $(LINK)

$(OBJDIR)/%.o: src/%.c src/*.h
	@mkdir -p $(OBJDIR)
	$(CC) $(OPT) $(FP) $(WARN) $(OMPFLAG) $(DEFS) $(INC) -c $< -o $@

clean:
	rm -rf build/obj build/obj_serial build/obj_static build/obj_mpi build/fcm_slab_portable build/fcm_slab_mpi build/fcm_slab_serial
.PHONY: clean
