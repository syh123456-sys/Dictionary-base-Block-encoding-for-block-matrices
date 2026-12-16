"""Postselect zero ancillas in exact CPU statevector simulations."""

from collections.abc import Iterable

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import Target
from qiskit_aer import AerSimulator

from protocols import Encoding


def projection_indices(encoding: Encoding, *, include_modes: bool) -> list[int]:
    """Statevector indices ordered as NumPy kron: block index first, mode last."""
    modes = 1 << encoding.r if include_modes else 1
    return [
        (block << encoding.block_qubits[0])
        | (mode << encoding.before.num_qubits)
        for block in range(1 << encoding.t)
        for mode in range(modes)
    ]


def _simulator_target(circuit: QuantumCircuit, simulator: AerSimulator) -> Target:
    """Build the lowered target used by the statevector simulation."""
    target = Target(num_qubits=circuit.num_qubits)
    for name in (
        "x",
        "h",
        "p",
        "ry",
        "rz",
        "cx",
        "ccx",
        "mcx",
        "swap",
        "u",
    ):
        target.add_instruction(
            simulator.target.operation_from_name(name),
            name=name,
        )
    return target


def _basis_input(circuit: QuantumCircuit, value: int) -> QuantumCircuit:
    """Create a computational-basis input circuit for one column."""
    state = QuantumCircuit(circuit.num_qubits)
    for qubit in range(state.num_qubits):
        if (value >> qubit) & 1:
            state.x(qubit)
    state.compose(circuit, inplace=True)
    return state


def simulate_columns(
    circuit: QuantumCircuit,
    indices: list[int],
    columns: Iterable[int],
    simulator: AerSimulator,
    batch_size: int = 4,
) -> np.ndarray:
    """Run each basis input and save its amplitude on every projected row."""
    target = _simulator_target(circuit, simulator)
    compiled = transpile(
        circuit,
        target=target,
        optimization_level=0,
        num_processes=1,
    )
    compiled.save_amplitudes(indices, label="block")

    columns = list(columns)
    matrix = np.empty((len(indices), len(columns)), dtype=complex)
    for start in range(0, len(columns), batch_size):
        batch = [
            _basis_input(compiled, indices[column])
            for column in columns[start:start + batch_size]
        ]
        result = simulator.run(batch, shots=1).result()
        if not result.success:
            raise RuntimeError(result.status)
        for offset in range(len(batch)):
            matrix[:, start + offset] = result.data(offset)["block"]
    return matrix


def verify(
    encoding: Encoding,
    reference: np.ndarray,
    physical_blocks: int,
    *,
    mode: str = "sectors",
    threads: int = 2,
    atol: float = 1e-10,
) -> tuple[np.ndarray, dict[str, object]]:
    """Verify the projected block encoding against the NumPy reference."""
    simulator = AerSimulator(
        method="statevector",
        device="CPU",
        precision="double",
        zero_threshold=0.0,
        max_parallel_threads=threads,
        max_parallel_experiments=1,
    )
    indices = projection_indices(encoding, include_modes=True)
    n_modes = 1 << encoding.r
    dimension = len(indices)

    if mode == "full":
        encoded = simulate_columns(
            encoding.circuit(), indices, range(dimension), simulator
        )
        full_columns: list[int] = list(range(dimension))
        full_error: float | None = None
        consistency_error: float | None = None
    elif mode == "sectors":
        encoded = np.zeros_like(reference, dtype=complex)
        sector_indices = projection_indices(encoding, include_modes=False)
        for k in range(n_modes):
            encoded[k::n_modes, k::n_modes] = simulate_columns(
                encoding.circuit(k),
                sector_indices,
                range(len(sector_indices)),
                simulator,
            )

        # Check complete projected columns of the unsliced circuit, including
        # off-sector rows and, when possible, a padded input.
        full_columns = sorted(
            {
                0,
                (physical_blocks // 2) * n_modes + n_modes // 2,
                physical_blocks * n_modes - 1,
                dimension - 1,
            }
        )
        actual = simulate_columns(
            encoding.circuit(), indices, full_columns, simulator
        )
        full_error = float(np.max(np.abs(actual - reference[:, full_columns])))
        consistency_error = float(
            np.max(np.abs(actual - encoded[:, full_columns]))
        )
    else:
        raise ValueError(f"Unknown verification mode: {mode}")

    difference = encoded - reference
    max_abs = float(np.max(np.abs(difference)))
    max_relative = max_abs / float(np.max(np.abs(reference)))
    frobenius = float(np.linalg.norm(difference))
    spectral = float(np.linalg.norm(difference, ord=2))
    physical_dim = physical_blocks * n_modes
    padding_error = max(
        float(np.max(np.abs(encoded[physical_dim:, :]), initial=0.0)),
        float(np.max(np.abs(encoded[:, physical_dim:]), initial=0.0)),
    )
    passed = all(
        value is None or (np.isfinite(value) and value <= atol)
        for value in (
            max_abs,
            spectral,
            padding_error,
            full_error,
            consistency_error,
        )
    )
    return encoded, {
        "verification": mode,
        "verified_columns": dimension,
        "full_circuit_columns": full_columns if mode == "sectors" else None,
        "full_circuit_column_count": len(full_columns),
        "max_abs_error": max_abs,
        "relative_max_abs_error": max_relative,
        "frobenius_error": frobenius,
        "spectral_error": spectral,
        "unscaled_spectral_error": encoding.alpha * spectral,
        "max_padding_amplitude": padding_error,
        "max_full_circuit_reference_error": full_error,
        "max_full_vs_sector_error": consistency_error,
        "atol": atol,
        "passed": bool(passed),
    }
