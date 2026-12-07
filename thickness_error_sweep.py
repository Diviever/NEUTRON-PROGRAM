"""Find 10 NiMo/Ti mirrors and plot <R> versus random thickness error.

Run: python thickness_error_sweep.py
Headless: python thickness_error_sweep.py --no-show
See thickness_error_sweep.md for the experiment assumptions and output files.
"""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from calculation import (
    Interface, Material, build_stack, critical_q, mean_reflectivity,
    neutron_reflectivity, q_grid,
)
from optimizer import ArrayDescent, M_REFERENCE, hayter_mook_start, optimize, reference_for_m
from structure_file import load_library


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=positive_int, default=10, help="number of structures (10)")
    parser.add_argument("--seed", type=int, default=20261105, help="reproducible experiment seed")
    parser.add_argument("--m", type=float, default=2.5)
    parser.add_argument("--target", type=float, default=0.92)
    parser.add_argument("--handicap", type=float, default=5.0, help="thickness grouping, percent")
    parser.add_argument("--sigma", type=float, default=3.0, help="boundary roughness, angstrom")
    parser.add_argument("--start-jitter", type=float, default=10.0,
                        help="Gaussian perturbation of initial thicknesses, percent")
    parser.add_argument("--error-step", type=float, default=1.0, help="error increment, percent")
    parser.add_argument("--error-max", type=float, default=20.0, help="largest error, percent")
    parser.add_argument("--distribution", choices=("gauss", "uniform"), default="gauss")
    parser.add_argument("--realizations", type=positive_int, default=1,
                        help="random error realizations per structure and error value")
    parser.add_argument("--q-points", type=positive_int, default=800)
    parser.add_argument("--n-start", type=positive_int, help="first number of NiMo/Ti periods")
    parser.add_argument("--n-max", type=positive_int, default=1000, help="maximum periods")
    parser.add_argument("--max-iter", type=positive_int, default=300, help="iterations per period count")
    parser.add_argument("--patience", type=positive_int, default=40)
    parser.add_argument("--output", type=Path, help="output directory (default: timestamped results folder)")
    parser.add_argument("--no-show", action="store_true", help="save plots without opening a window")
    args = parser.parse_args()
    numbers = (args.m, args.target, args.handicap, args.sigma, args.start_jitter,
               args.error_step, args.error_max)
    if not all(math.isfinite(value) for value in numbers):
        parser.error("numeric parameters must be finite")
    if args.m <= 1 or not 0 < args.target <= 1:
        parser.error("m must be > 1 and target must be in (0, 1]")
    if args.seed < 0 or min(args.sigma, args.start_jitter, args.handicap) < 0:
        parser.error("seed, sigma, start-jitter and handicap must be nonnegative")
    if args.error_step <= 0 or not 0 < args.error_max <= 50:
        parser.error("error-step must be > 0 and error-max must be in (0, 50]")
    if args.q_points < 50:
        parser.error("q-points must be at least 50")
    if args.n_start is None:
        layers, _, _ = reference_for_m(args.m, M_REFERENCE)
        args.n_start = max(2, round(0.7 * layers / 2))
    if args.n_max < args.n_start:
        parser.error("n-max must be >= n-start")
    return args


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def evaluate(materials, N, ambient, substrate, q, q_top, interface):
    values, thicknesses, roughness = build_stack(materials, N, ambient, substrate, interface)
    R = neutron_reflectivity(values, thicknesses, q, roughness)
    result = mean_reflectivity(R, q, q_top)
    if not math.isfinite(result):
        raise RuntimeError("Nonfinite mean reflectivity; check the calculation parameters.")
    return result


def find_structure(args, library, q, q_top, init_seed, folder, index):
    materials = [Material(name, library[name][0], epsilon=library[name][1], sigma=args.sigma)
                 for name in ("NiMo", "Ti")]
    ambient = Material("Vacuum", library["Vacuum"][0], epsilon=library["Vacuum"][1])
    substrate = Material("SiO2", library["SiO2"][0], epsilon=library["SiO2"][1], sigma=args.sigma)
    hayter_mook_start(materials, args.m, q_top / args.m)
    rng = np.random.default_rng(init_seed)
    for material in materials:
        # Independent starting profiles make the otherwise deterministic searches different.
        material.user = np.maximum(material.thicknesses(args.n_start)
                                   * (1 + args.start_jitter / 100 * rng.standard_normal(args.n_start)), 1.0)
        material.mode = "user"
    gd = ArrayDescent(
        materials, args.n_start, ambient, substrate, Interface(method="factor"), q, q_top,
        step=2.0, step_decay=100, d_min=10.0, penalty_weight=10.0,
        beta1=0.9, beta2=0.999, sort_layers=True, group_handicap=args.handicap,
    )
    history = []

    def progress(N, iteration, mean_R, best_R):
        history.append((N, iteration, mean_R, best_R))
        if iteration == 1 or iteration % 50 == 0 or mean_R >= args.target:
            print(f"Structure {index}/{args.runs}: N={N}, iteration={iteration}, "
                  f"<R>={mean_R:.6f}, best={best_R:.6f}", flush=True)
        return True

    status = optimize(gd, args.target, args.n_start, args.n_max, 1.15,
                      args.max_iter, args.patience, 1e-5, progress)
    baseline = evaluate(materials, gd.N, ambient, substrate, q, q_top, Interface(method="factor"))
    write_csv(folder / "optimization.csv", ("periods", "iteration", "mean_R", "best_R"), history)
    write_csv(folder / "layers.csv", ("layer_top_first", "period_top_first", "material", "thickness_A"),
              ((2 * period + j + 1, period + 1, material.name, float(material.user[period]))
               for period in range(gd.N) for j, material in enumerate(materials)))
    (folder / "search.json").write_text(json.dumps({
        "status": status, "periods": gd.N, "baseline_R": baseline,
        "target_reached": baseline >= args.target, "initialization_seed": init_seed,
    }, indent=2), encoding="utf-8")
    if status != "success" or baseline < args.target:
        raise RuntimeError(f"Structure {index}: target {args.target} was not reached "
                           f"(<R>={baseline:.6f}, N={gd.N}). Saved diagnostics in {folder}. "
                           "Increase --n-max or --max-iter, or change --seed.")
    return materials, gd.N, ambient, substrate, baseline


def scan_errors(args, materials, N, ambient, substrate, q, q_top, errors, seeds):
    # No optimization and no mutation of the nominal arrays during this scan.
    before = [material.user.copy() for material in materials]
    curves = np.empty((len(errors), len(seeds)))
    for i, percent in enumerate(errors):
        for j, seed in enumerate(seeds):
            interface = Interface(method="factor", thickness_error=float(percent) / 100,
                                  seed=seed, error_shape=args.distribution)
            curves[i, j] = evaluate(materials, N, ambient, substrate, q, q_top, interface)
    for material, saved in zip(materials, before):
        if not np.array_equal(material.user, saved):
            raise RuntimeError("The nominal structure changed during the error scan.")
    return curves


def save_plot(plt, output, args, errors, results):
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    for result in results:
        curve = result["values"].mean(axis=1)
        ax.plot(errors, curve, marker="o", markersize=3, linewidth=1.4,
                label=f"Structure {result['index']:02d}: N={result['N']}, R(0)={result['baseline']:.4f}")
    ax.axhline(args.target, color="0.4", linestyle="--", linewidth=1, label=f"Target {args.target:g}")
    ax.set(xlabel=("Thickness error, % (standard deviation)" if args.distribution == "gauss"
                   else "Thickness error, % (uniform half-width)"),
           ylabel=r"Mean reflectivity $\langle R\rangle$ over $q\leq m q_c$",
           title=f"NiMo/Ti, m={args.m:g}, grouping={args.handicap:g}%, roughness={args.sigma:g} Å\n"
                 f"{args.realizations} error realization(s) per structure; fixed nominal layers",
           xlim=(0, args.error_max), ylim=(0, 1.01))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best", ncol=2)
    fig.savefig(output / "reflectivity_vs_thickness_error.png", dpi=180)
    fig.savefig(output / "reflectivity_vs_thickness_error.svg")
    return fig


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = arguments()
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = args.output or (Path(__file__).resolve().parent / "thickness_error_results"
                             / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=True)
    library = load_library()
    q_c = critical_q(library["NiMo"][0])  # Same convention as target_edge() in the GUI.
    q_top = args.m * q_c
    q = q_grid(q_top, 0.001, 1.3, args.q_points)
    errors = np.arange(0.0, args.error_max, args.error_step)
    errors = np.append(errors, args.error_max)
    sequences = np.random.SeedSequence(args.seed).spawn(args.runs)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(q_c=q_c, q_top=q_top, q_min=0.001, q_max_factor=1.3,
                  error_percent=errors.tolist(), potentials_u_eV={k: v[0] for k, v in library.items()},
                  substrate="SiO2", ambient="Vacuum", roughness_method="factor",
                  adam_step=2.0, step_decay=100, d_min_A=10.0, penalty_weight=10.0,
                  beta1=0.9, beta2=0.999, growth=1.15, min_gain=1e-5)
    (output / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Results: {output.resolve()}\nq_c(NiMo)={q_c:.8f}, q_top={q_top:.8f} A^-1", flush=True)
    results = []
    fig = None
    for index, sequence in enumerate(sequences, 1):
        folder = output / f"structure_{index:02d}"
        folder.mkdir()  # Refuse to overwrite a previous structure.
        init_sequence, error_sequence = sequence.spawn(2)
        init_seed = int(init_sequence.generate_state(1)[0])
        seeds = [int(s.generate_state(1)[0]) for s in error_sequence.spawn(args.realizations)]
        materials, N, ambient, substrate, baseline = find_structure(
            args, library, q, q_top, init_seed, folder, index)
        values = scan_errors(args, materials, N, ambient, substrate, q, q_top, errors, seeds)
        if not np.allclose(values[0], baseline, rtol=0, atol=1e-12):
            raise RuntimeError("Zero-error scan does not match the optimized structure.")
        write_csv(folder / "error_scan.csv", ("thickness_error_percent", "realization", "seed", "mean_R"),
                  ((float(error), j + 1, seed, float(values[i, j]))
                   for i, error in enumerate(errors) for j, seed in enumerate(seeds)))
        results.append(dict(index=index, N=N, baseline=baseline, values=values))
        write_csv(output / "summary.csv", ("structure", "periods", "layers", "thickness_error_percent",
                                          "mean_R", "std_R_over_realizations"),
                  ((r["index"], r["N"], 2 * r["N"], float(error), float(row.mean()), float(row.std()))
                   for r in results for error, row in zip(errors, r["values"])))
        if fig is not None:
            plt.close(fig)
        fig = save_plot(plt, output, args, errors, results)
        print(f"Structure {index} saved: {2*N} layers, R(0%)={baseline:.6f}, "
              f"R({args.error_max:g}%)={values[-1].mean():.6f}", flush=True)
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
