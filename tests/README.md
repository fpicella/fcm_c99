# Tests

All scripts are run from the `fcm_c99/` folder and use the OpenMP build `build_serial/fcm_slab`
(`cmake -S . -B build_serial -DFCM_MPI=OFF && cmake --build build_serial`). They need Python 3 with NumPy
(SciPy for `validate_accumulation.py`, Matplotlib for the figures).

| script | what it checks | time |
|---|---|---|
| `run_tests.py [--quick]` | runs the three scripts below and short simulations (3D, `planar = xz`, `planar = xy`), checks fixed tolerances, exit status 0 if all pass (used in GitHub Actions); `--quick` skips `validate_squirmer.py` | ~5 min on 4 cores (`--quick`: ~1 min) |
| `validate_analytic.py` | one solver call per configuration against analytical mobilities: sphere in a periodic cube (Hasimoto 1959), sphere moving normal to a rigid wall and to a free surface (Brenner 1961), pair of spheres along and across their line of centres (Batchelor 1976). Writes `work/validate/validate_analytic.json` | ~20 s |
| `validate_contact.py` | limit of the method near contact: sphere moving normal to a rigid wall down to a gap of 0.02a, for envelope widths sigma = 0.28a, 0.56a (default) and 1.13a, and grid h = sigma/2 for the default, against Brenner (1961). Not a pass/fail test. Writes `work/validate/validate_contact.json` | ~3 min |
| `validate_squirmer.py` | squirmer singularities (stresslet, source dipole), grid h = sigma/2: flow around one squirmer against Blake (1971); velocity and rotation rate of a tilted squirmer near a no-slip wall and near the free surface against the far field of the image system (Blake 1971; Berke et al. 2008), extrapolated in the box width. Writes `work/squirmer/validate_squirmer.json` | ~3.5 min |
| `convergence_squirmer.py` | effect of the numerical parameters on the squirmer tests: grid h = sigma and sigma/2, box width, distance d/a = 3 to 10 to the wall and to the free surface, against the point-singularity image system and against the same image system averaged over the Gaussian envelopes. Writes `work/squirmer/convergence_squirmer.json` | ~6 min |
| `validate_accumulation.py` | accumulation of gyrotactic cells under the free surface (`examples/accumulation_xz.in`, with and without hydrodynamic interactions) against the equilibrium profile of the continuum model (Ghorai & Hill 1999, eq. 21), with the diffusivity of generalised Taylor dispersion (`tools/fcm_theory.py`). Writes `work/accumulation/validate_accumulation.json` | ~20 min |
| `test_lid.py` | no-slip conditions on the grid (bottom and lid), mirror symmetry of a closed chamber, Brenner (1961) at the lid and at the bottom. Writes `work/lid/test_lid.json` | ~20 s |
| `aeff_stage1.py BIN WORKDIR [threads]` | full time integration for a_eff = 1, 2, 3: sinking cell, gyrotactic reorientation against its analytical solution, two passing pullers, sedimenting cloud of 1000 cells; figures and `stage1_summary.json` in WORKDIR | longer; 16 threads by default |

The figures of the user's guide and README are made by `python3 doc/make_figures.py` (from
`work/validate/validate_analytic.json`), `python3 doc/make_contact_figure.py` (from `work/validate/validate_contact.json`), `python3 doc/make_squirmer_figure.py` (from
`work/squirmer/validate_squirmer.json`), `python3 doc/make_convergence_figure.py` (from
`work/squirmer/convergence_squirmer.json`), `python3 doc/make_accumulation_figure.py` (from
`work/accumulation/validate_accumulation.json`), `python3 doc/make_flow_figure.py` (runs the solver, via
`tools/plot_flow.py`) and `python3 doc/make_bioconvection_figure.py` (from the run of `examples/bioconvection_xz.in`);
the sketch of the method by `python3 doc/make_fcm_sketch.py` (no input needed); the sketches of the test
configurations are drawn in each figure by the functions of `doc/sketches.py`.
Post-processing of any run folder: `python3 tools/fcm_post.py -h`; flow field of a configuration: `python3 tools/plot_flow.py -h`.
