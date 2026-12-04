"""
Automated tests of fcm_c99: runs the analytical validation (validate_analytic.py, validate_squirmer.py), the
wall tests (test_lid.py) and short runs (3D, vertical plane, horizontal plane) with the OpenMP build, and checks
the results against fixed tolerances.
Run from fcm_c99/ after building build_serial/fcm_slab:   python3 tests/run_tests.py [--quick]
About 5 minutes on 4 cores (--quick: about one minute, without the squirmer tests). Exit status 0 if every
check passes.
"""
import os, sys, json, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
quick = "--quick" in sys.argv
for script in ("validate_analytic.py", "test_lid.py") + (() if quick else ("validate_squirmer.py",)):
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True, stdout=subprocess.DEVNULL)
V = json.load(open(os.path.join(HERE, "work", "validate", "validate_analytic.json")))
W = json.load(open(os.path.join(HERE, "work", "lid", "test_lid.json")))
# smoke test of the run mode: a small no-slip slab with swimming cells, 20 time steps
BIN = os.path.join(HERE, "..", "build_serial", "fcm_slab")
smoke = os.path.join(HERE, "work", "smoke")
log = subprocess.run([BIN, os.path.join(HERE, "..", "examples", "slab_small.in"), "out=" + smoke, "T=5", "resume=0",
                      "threads=2"], check=True, capture_output=True, text=True).stdout.strip().splitlines()
# planar runs: the vertical plane keeps y and e_y fixed, the horizontal plane keeps z and e_z fixed
import numpy as np
planar = {}
for mode, extra in (("xz", ["Ly=6"]), ("xy", ["H=20", "ncells=100", "z_plane=10", "vs=0", "B=0"])):
    d = os.path.join(HERE, "work", "planar_" + mode)
    subprocess.run([BIN, os.path.join(HERE, "..", "examples", "slab_small.in"), "out=" + d, "T=5", "resume=0", "threads=2",
                    "planar=" + mode] + extra, check=True, capture_output=True)
    S = np.load(os.path.join(d, "run.npz"))["snaps"].astype(float)
    k = 1 if mode == "xz" else 2
    planar[mode] = max(np.ptp(S[:, :, k], axis=0).max(), np.abs(S[:, :, 3 + k]).max())

checks = []
def check(name, value, tol):
    checks.append((name, value, tol, abs(value) <= tol))

check("Hasimoto (1959), periodic cube, max rel. error", max(abs(q["rel_err"]) for q in V["hasimoto"]), 2e-3)
check("Brenner (1961), no-slip wall, d >= 3a", max(abs(q["rel_err"]) for q in V["brenner_wall"] if q["d"] >= 3), 1e-2)
check("Brenner (1961), free surface, d >= 3a", max(abs(q["rel_err"]) for q in V["brenner_free"] if q["d"] >= 3), 5e-3)
check("Brenner (1961), no-slip lid, d >= 3a", max(abs(q["rel_err"]) for q in W["brenner"] if q["d"] >= 3), 1e-2)
check("Batchelor (1976), pair across, r >= 3a", max(abs(q["across_err"]) for q in V["batchelor"] if q["r"] >= 3), 2e-3)
check("Batchelor (1976), pair along, r >= 6a", max(abs(q["along_err"]) for q in V["batchelor"] if q["r"] >= 6), 5e-3)
check("no-slip bottom: max |u| on the wall / max |u|", W["wall_bottom_max"], 1e-12)
check("no-slip lid: max |u| on the wall / max |u|", W["wall_top_max"], 1e-12)
check("mirror symmetry z -> H - z, stencil P = 7", max(W["mirror_U_P7"], W["mirror_W_P7"]), 1e-9)

for mode in ("xz", "xy"):
    check("planar = %s: drift out of the plane (position, orientation)" % mode, planar[mode], 1e-6)
if not quick:
    Q = json.load(open(os.path.join(HERE, "work", "squirmer", "validate_squirmer.json")))
    check("squirmer flow (Blake 1971), along and across the axis", max(q["err"] for q in Q["field"] if q["theta"] in (0, 90)), 2e-2)
    rel = lambda q, k: abs(q[k] / q[k + "_exact"] - 1)
    check("squirmer near the free surface, rotation rate, h >= 3a", max(rel(q, "dthdt") for q in Q["free"]), 3e-2)
    check("squirmer near the free surface, u_z, h >= 4a", max(rel(q, "Uz") for q in Q["free"] if q["h"] >= 4), 6e-2)
    check("squirmer near the wall, u_z and rotation rate, h >= 6a",
          max(max(rel(q, "Uz"), rel(q, "dthdt")) for q in Q["wall"] if q["h"] >= 6), 1.5e-1)
checks.append(("run mode: small slab ends with a 'done' line and run.npz", 0.0, 0.0,
               log[-1].startswith("done") and os.path.exists(os.path.join(smoke, "run.npz"))))
ok = all(c[3] for c in checks)
for name, v, tol, passed in checks:
    print("%-4s %-52s %.2e (tolerance %.0e)" % ("ok" if passed else "FAIL", name, abs(v), tol))
print("all tests passed" if ok else "SOME TESTS FAILED")
sys.exit(0 if ok else 1)
