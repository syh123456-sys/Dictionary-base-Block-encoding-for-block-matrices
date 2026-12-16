"""Run the Section V Qiskit experiments and export reproducibility data."""

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import qiskit
import qiskit_aer
from qiskit import qpy, transpile

from models import Hamiltonian, build_tidal, build_wave
from protocols import Protocol, build_encoding, nonzero_blocks
from verification import verify


CASES: dict[str, dict[str, object]] = {
    "wave-small": {
        "n_x": 4, "n_xi": 8, "length_x": 1.0, "c": 1.0, "length": 1.0,
    },
    "wave-large": {
        "n_x": 8, "n_xi": 16, "length_x": 1.0, "c": 1.0, "length": 1.0,
    },
    "tidal": {
        "n_theta": 4,
        "n_lambda": 16,
        "n_xi": 4,
        "zonal_mode": 1,
        "radius": 6.371e6,
        "omega": 7.292e-5,
        "gravity": 9.81,
        "depth": 1000.0,
        "length": 1.0,
        "reference_divergence": False,
    },
    "tidal-reference": {
        "n_theta": 4,
        "n_lambda": 16,
        "n_xi": 4,
        "zonal_mode": 1,
        "radius": 6.371e6,
        "omega": 7.292e-5,
        "gravity": 9.81,
        "depth": 1000.0,
        "length": 1.0,
        "reference_divergence": True,
    },
}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the reproduction experiments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        nargs="+",
        default=["all"],
        choices=["all", *CASES],
        help=(
            "all selects the three paper cases. Add tidal-reference to "
            "compare the old stencil."
        ),
    )
    parser.add_argument(
        "--protocol",
        choices=["both", "norm", "block"],
        default="both",
    )
    parser.add_argument(
        "--verification",
        choices=["sectors", "full"],
        default="sectors",
    )
    parser.add_argument(
        "--threads",
        type=int,
        choices=range(1, 17),
        default=2,
        metavar="N",
        help="CPU threads per Aer simulation (1-16)",
    )
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--basis-counts",
        action="store_true",
        help="Also transpile to u/cx at optimization level 0",
    )
    parser.add_argument(
        "--all-position-bits",
        action="store_true",
        help="Use all 2t position bits in the norm protocol",
    )
    parser.add_argument("--save-matrices", action="store_true")
    parser.add_argument("--export-circuits", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.atol) or args.atol <= 0:
        parser.error("--atol must be finite and positive")
    return args


def _basis_counts(circuit, args: argparse.Namespace) -> dict[str, int]:
    """Transpile to u/cx and count the basis gates."""
    lowered = transpile(
        circuit,
        basis_gates=["u", "cx"],
        optimization_level=0,
        seed_transpiler=37,
        num_processes=1,
    )
    return {
        "basis_u": int(lowered.count_ops().get("u", 0)),
        "basis_cx": int(lowered.count_ops().get("cx", 0)),
        "basis_depth": lowered.depth(),
    }


def _save_matrices(
    case: str,
    model: Hamiltonian,
    protocol: Protocol,
    target: np.ndarray,
    encoded: np.ndarray,
    alpha: float,
    path: Path,
) -> None:
    """Save the matrices and targets of one experiment."""
    np.savez_compressed(
        path / f"{case}-{protocol}.npz",
        H=model.matrix,
        A=model.generator,
        H1=model.h1,
        H2=model.h2,
        mu=model.modes,
        target=target,
        encoded=encoded,
        alpha=np.asarray(alpha),
    )


def evaluate(
    case: str,
    model: Hamiltonian,
    protocol: Protocol,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Build, simulate, and report one protocol/case pair."""
    start = perf_counter()
    hamiltonian = model.matrix
    encoding = build_encoding(
        model,
        protocol,
        all_position_bits=args.all_position_bits,
    )
    circuit = encoding.circuit()
    reference = hamiltonian / encoding.alpha
    encoded, errors = verify(
        encoding,
        reference,
        model.physical_blocks,
        mode=args.verification,
        threads=args.threads,
        atol=args.atol,
    )

    basis: dict[str, int] = {}
    if args.basis_counts:
        basis = _basis_counts(circuit, args)
    if args.save_matrices:
        _save_matrices(
            case,
            model,
            protocol,
            reference,
            encoded,
            encoding.alpha,
            args.out,
        )
    if args.export_circuits:
        with (args.out / f"{case}-{protocol}.qpy").open("wb") as handle:
            qpy.dump(circuit, handle)

    h_norm = float(np.max(np.abs(np.linalg.eigvalsh(hamiltonian))))
    entry_l1 = float(np.sum(np.abs(hamiltonian)))
    row: dict[str, object] = {
        "case": case,
        "protocol": protocol,
        "physical_dimension": model.physical_blocks * len(model.modes),
        "logical_dimension": len(hamiltonian),
        "nonzero_blocks": len(nonzero_blocks(model)),
        "keys": len(encoding.keys),
        "key_qubits": (len(encoding.keys) - 1).bit_length(),
        "block_index_qubits": encoding.t,
        "fourier_qubits": encoding.r,
        "alpha": encoding.alpha,
        "hamiltonian_spectral_norm": h_norm,
        "alpha_over_spectral_norm": encoding.alpha / h_norm,
        "entrywise_l1": entry_l1,
        "alpha_over_entrywise_l1": encoding.alpha / entry_l1,
        "full_qubits": circuit.num_qubits,
        "ancilla_qubits": circuit.num_qubits - encoding.t - encoding.r,
        "sector_qubits": encoding.before.num_qubits,
        "position_bits": encoding.positions,
        "rotation_controls": len(encoding.rotation_controls),
        "rotation_controls_with_fourier": len(encoding.rotation_controls) + encoding.r,
        "logical_operations": circuit.size(),
        "logical_depth": circuit.depth(),
        **basis,
        **errors,
        "elapsed_seconds": perf_counter() - start,
    }
    print(
        f"{case:16} {protocol:5} dim={len(hamiltonian):3} "
        f"keys={len(encoding.keys):2} alpha={encoding.alpha:.9g} "
        f"qubits={circuit.num_qubits:2} max={errors['max_abs_error']:.2e} "
        f"full-cols={errors['full_circuit_column_count']:3} "
        f"{'PASS' if errors['passed'] else 'FAIL'} "
        f"({row['elapsed_seconds']:.1f} s)",
        flush=True,
    )
    return row


def _selected_cases(args: argparse.Namespace) -> list[str]:
    """Expand the requested case list in the documented order."""
    names: list[str] = []
    for selection in args.case:
        if selection == "all":
            names.extend(("wave-small", "wave-large", "tidal"))
        else:
            names.append(selection)
    return list(dict.fromkeys(names))


def _write_results(
    args: argparse.Namespace,
    records: list[dict[str, object]],
    models: dict[str, Hamiltonian],
    case_names: list[str],
) -> None:
    """Write the JSON summary and CSV table."""
    summary = {
        "hamiltonian_convention": {
            "split": "A = H1 + i H2",
            "H2": "(A - A_dagger) / (2 i)",
            "target": "H = H1 ⊗ D_mu - H2 ⊗ I",
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "qiskit": qiskit.__version__,
            "aer": qiskit_aer.__version__,
            "aer_threads": args.threads,
            "simulator": "Aer CPU statevector, double precision",
        },
        "parameters": {case: CASES[case] for case in case_names},
        "experiments": records,
    }
    if {"tidal", "tidal-reference"} <= models.keys():
        corrected = models["tidal"].matrix
        difference = corrected - models["tidal-reference"].matrix
        difference_norm = float(np.linalg.norm(difference, ord=2))
        summary["tidal_stencil_comparison"] = {
            "spectral_difference": difference_norm,
            "relative_spectral_difference": difference_norm
            / float(np.linalg.norm(corrected, ord=2)),
            "max_abs_difference": float(np.max(np.abs(difference))),
        }

    json_path = args.out / "chapter5.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.out / "chapter5.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Results written to {json_path} and {args.out / 'chapter5.csv'}")


def main() -> int:
    """Run the requested cases and write the result files."""
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    case_names = _selected_cases(args)
    protocols = (
        ("norm", "block") if args.protocol == "both" else (args.protocol,)
    )

    records: list[dict[str, object]] = []
    models: dict[str, Hamiltonian] = {}
    for case in case_names:
        builder = build_tidal if case.startswith("tidal") else build_wave
        models[case] = builder(**CASES[case])
        for protocol in protocols:
            records.append(evaluate(case, models[case], protocol, args))

    _write_results(args, records, models, case_names)
    return 0 if all(row["passed"] for row in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
