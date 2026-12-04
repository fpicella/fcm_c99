<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="doc/logo/chlamy_logo_dark.svg">
    <img src="doc/logo/chlamy_logo_light.svg" width="160"
         alt="CHLAMY: Collective Hydrodynamics of Living Active Microswimmers and their sYnthetic twin">
  </picture>
</p>

# fcm_c99: a force-coupling Stokes solver for suspensions of point squirmers in a slab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24836098.svg)](https://doi.org/10.5281/zenodo.24836098)
[![tests](https://github.com/fpicella/fcm_c99/actions/workflows/tests.yml/badge.svg)](https://github.com/fpicella/fcm_c99/actions/workflows/tests.yml)

`fcm_c99` simulates active or passive spherical particles immersed in a Newtonian fluid at zero
Reynolds number. Passive particles are rigid spheres driven by external forces and torques; active
particles are point squirmers that swim, sink, are turned by gravity (gyrotaxis) and are dispersed by
rotational noise. The particles interact through the Stokes flow they create, computed with a spectral
force-coupling method (FCM; Maxey & Patel 2001, Lomholt & Maxey 2003, Delmotte et al. 2015). The code has been tested to work
with (i) large numbers of particles, (ii) interacting hydrodynamically with each other, (iii) in complex
environments: a horizontally periodic layer with a rigid bottom and a free surface (or a rigid lid) on top,
and dynamics restricted to a vertical or a horizontal plane. It was written to study bioconvection of
swimming micro-algae. The name stands for the force-coupling method (FCM), written in standard C99: as for
Basilisk (Popinet & Zaleski 2026), C99 is chosen because its basic structures are those that any physicist can
read and modify, and for its performance, universality and interoperability.

- standard C99 (gcc or clang, warning-free with `-std=c99 -pedantic -Wall -Wextra`), FFTW3, OpenMP, and
  optionally MPI (one run over several nodes);
- a [user's guide](doc/user_guide.pdf) with the equations, the method, the implementation, the validation
  and the parallel performance;
- a validation suite against analytical results for rigid spheres (Hasimoto 1959, Brenner 1961,
  Batchelor 1976) and for squirmers, in free space and near a wall or a free surface (Blake 1971a, b;
  Berke et al. 2008), with automated tests, and for the accumulation of gyrotactic cells under the surface
  against the continuum model (Ghorai & Hill 1999);
- a switch (`planar`) that restricts the dynamics to a vertical or a horizontal plane, and an example of
  bioconvection in a vertical plane.

## How to cite

Please cite the archived version of the code,

> F. Picella, *fcm_c99: a force-coupling Stokes solver for suspensions of point squirmers in a slab*,
> version 0.1.0, Zenodo (2026), doi:[10.5281/zenodo.24836099](https://doi.org/10.5281/zenodo.24836099)

GitHub's **"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) gives the BibTeX entry.

## Model and method in brief

Lengths are in units of the cell radius a, velocities of the swimming speed U0, and the viscosity is 1.
Cell n has centre X_n and swimming direction e_n, and acts on the fluid with

```
force     F_n = -6 pi vs z_hat + steric forces
torque    T_n = (4 pi / B) e_n x z_hat                       (gyrotaxis)
stresslet S_n = 4 pi B2 (e_n e_n - I/3),   B2 = beta B1       (beta > 0: puller)
source dipole q_n = (B1 / 3) e_n,           B1 = 3/2, so that U0 = 2 B1 / 3 = 1
```

The moments are spread on a uniform grid with a Gaussian of width a/sqrt(pi), the Stokes equations
are solved in Fourier space, and the velocity and rotation rate of each cell are Gaussian averages of
the flow. The self-contribution of the Gaussian is replaced by the exact isolated-cell values, so a
single cell sinks, swims and turns exactly as in the model; interactions are those of the Gaussian
multipoles. The free surface is a plane of symmetry (cosine and sine transforms in z), and the no-slip
wall is imposed by adding, for each horizontal wavevector, the homogeneous Stokes flow that cancels the
tangential velocity on the wall. Positions and orientations are advanced with second-order
Adams-Bashforth. Details in the [user's guide](doc/user_guide.pdf).

## Build

```
cmake -S . -B build_serial -DFCM_MPI=OFF && cmake --build build_serial      # OpenMP only
cmake -S . -B build && cmake --build build                                   # MPI + OpenMP if MPI and fftw3_mpi are found
```
Needs a C99 compiler (gcc, or clang with `libomp-dev` for OpenMP), cmake (>= 3.12), FFTW3 with `fftw3_omp`,
and zlib; MPI and `fftw3_mpi` are optional, and so is OpenMP (without it the binary is single-threaded).
On Ubuntu: `sudo apt install gcc cmake libfftw3-dev zlib1g-dev` (and `libfftw3-mpi-dev libopenmpi-dev`
for MPI). `CC=clang cmake ...` builds with clang. FFTW in a non-system place: `FFTW_DIR=/path/to/fftw cmake ...`, or build it in a user folder
with `./build_fftw.sh $HOME/opt/fftw`.
Hosts without cmake, and a portable static binary for clusters: see [BUILD_PORTABLE.md](BUILD_PORTABLE.md).

## Run

```
./build_serial/fcm_slab examples/slab_small.in threads=4              # OpenMP threads
mpirun -np 4 ./build/fcm_slab examples/slab_small.in threads=2         # MPI build: 4 ranks x 2 threads
./run_fcm.sh examples/wide_noslip.in 16                                # long run under nohup, with restarts
```
The input file has `key = value` lines (`#` starts a comment); any key can be overridden on the
command line. Outputs, in the folder `out`: `params.json` (all parameters), `run.npz` (diagnostics
time series, snapshots of positions and orientations every `every` steps, vertical profiles) and
`state.npz` (checkpoint, used by `resume = 1`).

The rotational noise comes from a 64-bit Mersenne twister (MT19937-64) seeded with `seed`, with normal variates
from Marsaglia's polar method; its state is saved in `state.npz`, so a resumed run continues the same sequence. With `plan = estimate` (FFTW plans that do not depend on timings) and
a given number of threads, a run is reproducible to the last bit, with gcc or clang, with or without
`-march=native`; with the default `plan = auto`, FFTW times its algorithms and runs agree to round-off.

| key | default | meaning |
|---|---|---|
| `Lx`, `Ly`, `H` | 150, `Lx`, 75 | box size (a); the grid may adjust it slightly, the values used are in params.json |
| `phi` | 0.015 | volume fraction |
| `vs`, `beta`, `B`, `Dr` | 0.2, 1, 40, 0.006 | sedimentation speed, B2/B1, gyrotactic number, rotational diffusivity |
| `T`, `dt`, `every`, `seed` | 400, 0.25, 20, 1 | duration, time step, steps between snapshots, random seed |
| `noslip`, `noslip_top` | 0, 0 | rigid bottom (otherwise free slip); rigid lid at z = H as well (needs `noslip = 1`) |
| `lock`, `passive`, `nohydro` | 0 | fixed orientations; no swimming; no hydrodynamic interactions |
| `slow`, `t0`, `t1` | 1, 0, 0 | swimming strength reduced linearly to `slow` x B1 between t0 and t1 |
| `split` | 1 | each cell replaced by `split` cells carrying 1/split of its force, torque and stresslet (null model for pair interactions) |
| `a_eff` | 1 | radius of the hydrodynamic envelope; the Gaussian width and the grid spacing follow it (a_eff = 2: 8x fewer grid points); self-mobilities and steric radius unchanged |
| `out`, `resume`, `init` | (required), 0, | output folder; restart from out/state.npz; start from a given state.npz or run.npz |
| `threads` | all cores | OpenMP and FFTW threads |
| `zsym` | 1 | 1: half domain with cosine/sine transforms in z; 0: doubled domain with explicit images (OpenMP only) |
| `k0fix` | 1 | no-slip: the horizontal-mean flow is replaced by the wall-bounded shear flow (wall slip at round-off) |
| `fft_grid` | 1 | grid sizes rounded up to even 2^a 3^b 5^c 7^d (h shrinks by < 1%, FFTs faster) |
| `plan`, `wisdom` | auto, | FFTW planner (`measure`, `estimate`, `auto`); FFTW wisdom file reused across restarts |
| `planar`, `z_plane` | none, H/2 | `xz`: cells on the vertical plane y = Ly/2, motion in x-z, rotation about y; `xy`: cells on the plane z = z_plane, motion in x-y, rotation about z (see below) |
| `ncells` | | number of cells (overrides `phi`) |

`examples/` has input files for a small test slab, wide and dense no-slip slabs, the vertical-plane
bioconvection example and the accumulation test.

## Planar dynamics and bioconvection in a vertical plane

With `planar = xz` the cells form a sheet on the plane y = Ly/2, repeated with the period Ly (take Ly of a
few radii); by symmetry their motion stays in the plane, and the noise acts about y only. The flow is still
three-dimensional, so the sheet has the mean density and buoyancy of a suspension of volume fraction phi,
at the cost of a box Lx x Ly x H. With `planar = xy` the cells are held on a horizontal plane; the holding
forces are not added to the flow, so this mode is meant for `vs = 0`, `B = 0`. Details in the guide.

```
./build_serial/fcm_slab examples/bioconvection_xz.in           # 458 cells, 80a x 60a, T = 800: under a minute on 4 cores
python3 tools/fcm_post.py concentration runs/bioconvection_xz  # also: snapshot, profile, frames (movie); output in runs/.../post/
python3 doc/make_bioconvection_figure.py                       # doc/fig_bioconvection.png
```

![Bioconvection in a vertical plane](doc/fig_bioconvection.png)

*Gyrotactic pullers (beta = 1, B = 5) in a vertical plane, no-slip bottom, free surface; the box holds one
descending plume. (a) Cells at t = 800 a/U0, coloured by e_z. (b) Mean concentration over 300 <= t <= 800 in
the frame of the plume (colour range set by the bulk). (c) Cells in the bulk per column against time, lab
frame; dots, plume centre. (d) Vertical concentration profiles: horizontal mean (black) and through the plume
(blue).*

## Tests

```
python3 tests/run_tests.py          # about 5 minutes on 4 cores (--quick: 1 minute, no squirmer tests)
```
runs the analytical validation and the wall tests below, plus short simulations (3D and both planar
modes), and checks fixed tolerances; needs build_serial/fcm_slab and NumPy. They run in GitHub Actions on every push. Details in [`tests/README.md`](tests/README.md).

## Validation

Each figure shows the configuration of its test next to the results; `tests/validate_analytic.py`,
`tests/validate_contact.py` and `tests/validate_squirmer.py` set the input keys of each and can be used as templates.

![Validation](doc/fig_validation.png)

*(a-c) Configurations: (a) sphere in a periodic cube (Hasimoto 1959); (b) sphere moving normal to a wall or a
free surface, centre at distance d (Brenner 1961); (c) two spheres moving along or across their line of centres
(Batchelor 1976). (d-f) Results; lines: analytical; symbols: fcm_c99.*

Mobility 6 pi mu a U / F, single solver calls, a_eff = 1 (`tests/validate_analytic.py`, `tests/test_lid.py`):

| case | range | max. relative error |
|---|---|---|
| periodic cube (Hasimoto 1959) | 8a <= L <= 48a | 6e-4 |
| rigid wall, motion normal to it (Brenner 1961) | gap >= one diameter (d >= 3a) | 0.8% (0.06% for d >= 6a) |
| free surface, motion normal to it (Brenner 1961) | d >= 3a | 0.4% (0.05% for d >= 6a) |
| rigid lid (Brenner 1961) | d >= 3a | 0.8%, same as the bottom wall to 1e-4 |
| pair across the line of centres (Batchelor 1976) | r >= 3a | 3e-4 |
| pair along the line of centres (Batchelor 1976) | r >= 6a | 0.25% (1.1% at r = 4a) |
| tangential velocity on the rigid walls | | 5e-18 of the maximum velocity |

**Squirmers** (`tests/validate_squirmer.py`, grid h = sigma/2):

![Squirmer validation](doc/fig_squirmer.png)

*(a, b) Configurations. (c) Radial velocity along (circles) and across (squares) the swimming direction (Blake
1971a). (d) Vertical velocity and (e) rotation rate of a squirmer tilted by 30 degrees at distance d from the wall
or the free surface (image systems, Blake 1971b; Berke et al. 2008).*

| case | range | max. relative error |
|---|---|---|
| flow around a squirmer, beta = 1, 0, -1 (Blake 1971a) | 3a <= r <= 10a, along and across the axis | 0.9% (3% at 45 degrees, where the flow is weak) |
| squirmer near the free surface, rotation rate | d >= 3a | 1.3% |
| squirmer near the free surface, vertical velocity | d >= 4a | 4% (2% for d >= 6a) |
| squirmer near the no-slip wall, vertical velocity and rotation rate | d = 6a; d = 10a | 3-8%; 0.2-5% |

With the default grid h = sigma, an off-grid squirmer has a spurious self-induced velocity and rotation
rate of order 1e-4 (U0 and U0/a), small against the swimming speed and the gyrotactic rate 1/2B.

Closer than one diameter to a wall the error grows (5% at d = 2a), and along the line of centres the
pair differs from Batchelor by the term 15/(4 r^4) of the stresslet induced on a rigid sphere: the
method represents each cell by prescribed moments only, without lubrication or induced stresslets.

**Near contact** (`tests/validate_contact.py`, about 3 minutes on 4 cores): the same wall test down to a gap of
0.02a, for three widths of the Gaussian envelope (a_eff = 0.5, 1, 2).

![Near contact](doc/fig_contact.png)

*(a) Configuration. (b) Mobility and (c) ratio to the exact mobility, against the gap d - a; line: Brenner (1961);
symbols: fcm_c99.*

The exact mobility vanishes like the gap (lubrication), while the computed one stays finite at contact
(0.23 for the default width): at a gap of 0.1a the velocity is 3 times too large. No width, and no grid
refinement (h = sigma/2 changes the results by less than 1%), removes this error, which is that of the model.
The code is meant for suspensions in which close approaches are brief, not for dense packings or particles
confined in gaps smaller than their size.
`tests/aeff_stage1.py` (full time integration, a_eff = 1, 2, 3) checks gyrotactic reorientation
against its analytical solution (3e-6 in e_z for a_eff = 1) and shows that a sedimenting cloud of 1000
cells keeps its speed to 0.8% at a_eff = 3, for a cost per step 15 times smaller.

**Accumulation under the free surface** (`tests/validate_accumulation.py`, `examples/accumulation_xz.in`,
about 20 minutes on 4 cores):

![Accumulation](doc/fig_accumulation.png)

*Gyrotactic cells (B = 3, Dr = 0.75, Vs = 0.05 U0) in a vertical plane, against the continuum model of
Pedley & Kessler (1992) used by Ghorai & Hill (1999), whose equilibrium is the exponential profile of their
eq. 21 with decay length D/W_c (diffusivity D from generalised Taylor dispersion, Hill & Bees 2002;
`tools/fcm_theory.py`). (a) Configuration. (b) Profiles in time without hydrodynamic interactions (symbols)
and the continuum model (lines). (c) Mean height. (d) Equilibrium profiles. In the dilute run the fitted decay length is 10.2a +- 0.2a, against 9.95a for the exact decay
length of the particle model and 9.72a for D/W_c; with hydrodynamic interactions the layer becomes
unstable and plumes mix the cells.*

## Performance

On one 64-core AMD EPYC 7713P node (shared, so timings are indicative; data in `doc/scaling_data.json`),
a slab of 99,007 cells on an 864 x 864 x 432 grid takes 42.2 s per step on one core and 6.1 s on eight OpenMP
threads (87% efficiency); MPI ranks are slower on one node (10.5 s on eight). On whole nodes of the MeSU cluster
(two AMD EPYC 9354, 64 cores per node; data in `doc/scaling_mesu.json`), the same slab takes 0.87 s per step on
64 OpenMP threads and 0.51 s with 512 MPI ranks on eight nodes; slabs four and eight times larger go from 4.42 to
1.93 s and from 9.03 to 3.50 s between one and eight nodes. The cheapest runs, in core-hours, use 8 to 32 OpenMP
threads on one node. In weak scaling, up to 804,110 cells on eight nodes, the efficiency is 29% with pure MPI and
55% with 8 ranks of 8 threads per node. OpenMP threads are the faster choice on one node, and MPI is meant for
problems that need the memory of several nodes. Details in the guide.

![Scaling on one node](doc/fig_scaling.png)

![Scaling on several nodes](doc/fig_scaling_mesu.png)

## Contents

| path | content |
|---|---|
| [`src/`](src) | the solver: `fcm.c`/`fcm.h` (spreading, Fourier solution, averaging; periodic box and half-domain slab), `fcm_kernels.h` (stencil weights and Fourier operator shared by the solvers), `wall.c` (no-slip correction, one or two walls), `fcm_mpi.c` (MPI slab solver), `main.c` (input, cell dynamics, diagnostics, output), `npz.c` (NumPy file input/output), `rng.c` (random numbers), `util.c` (errors, allocation, timing) |
| [`examples/`](examples) | input files, including `bioconvection_xz.in` and `accumulation_xz.in` (vertical plane) |
| [`tests/`](tests) | validation and automated tests |
| [`doc/`](doc) | user's guide (LaTeX source and PDF) and the scripts of its figures |
| [`tools/`](tools) | `fcm_post.py`: post-processing of a run folder (snapshots, mean concentration, profiles, sequences, movie frames); `plot_flow.py`: flow field around squirmers, free or near a boundary; `fcm_theory.py`: mean swimming and diffusivity of gyrotactic swimmers (generalised Taylor dispersion), used by the accumulation test |
| `run_fcm.sh`, `build_fftw.sh` | background runs with automatic restart; FFTW build in a user folder |

## Limitations

Spherical cells represented by prescribed multipoles (no lubrication, no induced stresslets, so wrong near
contact); flat
free surface; explicit time step; memory proportional to the grid (the four fields of a 10^9-point
grid take 32 GB). No GPU version yet.

## License

BSD 3-Clause, see [`LICENSE`](LICENSE).

The code, tests and documentation were prepared with the help of Anthropic's Claude Opus 5.5; the
author designed the model and the method, checked the results and takes full responsibility for the
content.

Contact: Francesco Picella, <francesco.picella@sorbonne-universite.fr>, <https://francescopicella.com>

## References

- G. K. Batchelor, Brownian diffusion of particles with hydrodynamic interaction, J. Fluid Mech. 74, 1–29 (1976).
- A. P. Berke, L. Turner, H. C. Berg and E. Lauga, Hydrodynamic attraction of swimming microorganisms by surfaces, Phys. Rev. Lett. 101, 038102 (2008).
- J. R. Blake, A spherical envelope approach to ciliary propulsion, J. Fluid Mech. 46, 199–208 (1971a).
- J. R. Blake, A note on the image system for a stokeslet in a no-slip boundary, Proc. Camb. Phil. Soc. 70, 303–310 (1971b).
- H. Brenner, The slow motion of a sphere through a viscous fluid towards a plane surface, Chem. Eng. Sci. 16, 242–251 (1961).
- B. Delmotte, E. E. Keaveny, F. Plouraboué and E. Climent, Large-scale simulation of steady and time-dependent active suspensions with the force-coupling method, J. Comput. Phys. 302, 524–547 (2015).
- S. Ghorai and N. A. Hill, Development and stability of gyrotactic plumes in bioconvection, J. Fluid Mech. 400, 1–31 (1999).
- H. Hasimoto, On the periodic fundamental solutions of the Stokes equations and their application to viscous flow past a cubic array of spheres, J. Fluid Mech. 5, 317–328 (1959).
- N. A. Hill and M. A. Bees, Taylor dispersion of gyrotactic swimming micro-organisms in a linear flow, Phys. Fluids 14, 2598–2605 (2002).
- S. Lomholt and M. R. Maxey, Force-coupling method for particulate two-phase flow: Stokes flow, J. Comput. Phys. 184, 381–405 (2003).
- M. R. Maxey and B. K. Patel, Localized force representations for particles sedimenting in Stokes flow, Int. J. Multiphase Flow 27, 1603–1626 (2001).
- T. J. Pedley and J. O. Kessler, Hydrodynamic phenomena in suspensions of swimming microorganisms, Annu. Rev. Fluid Mech. 24, 313–358 (1992).
- S. Popinet and S. Zaleski, Multiscale multiphase flow: a numerical perspective, J. Fluid Mech., preprint hal-05883725 (2026).
