"""Dictionary construction and gate-level implementations of Theorems 1 and 2."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UCRYGate, UCRZGate

from models import Hamiltonian

Protocol = Literal["norm", "block"]


@dataclass(frozen=True)
class Block:
    """A non-zero diagonal block at the given block position."""

    row: int
    col: int
    diagonal: np.ndarray
    norm: float


@dataclass(frozen=True)
class Key:
    """A dictionary key collecting blocks with the same classification label."""

    blocks: tuple[Block, ...]

    @property
    def weight(self) -> float:
        """Return the common spectral norm of the blocks in this key."""
        return self.blocks[0].norm

    @property
    def mapping(self) -> dict[int, int]:
        """Return the column-to-row partial bijection of this key."""
        return {block.col: block.row for block in self.blocks}


def nonzero_blocks(model: Hamiltonian) -> list[Block]:
    """Return all non-zero diagonal blocks of a discretized Hamiltonian."""
    blocks: list[Block] = []
    for row, col in zip(*np.nonzero((model.h1 != 0) | (model.h2 != 0))):
        diagonal = model.h1[row, col] * model.modes - model.h2[row, col]
        norm = float(np.max(np.abs(diagonal)))
        if norm > 0:
            blocks.append(Block(int(row), int(col), diagonal, norm))
    return blocks


def _match_blocks(group: list[Block]) -> list[Key]:
    """Split one block class into first-fit row/column matchings."""
    matchings: list[tuple[list[Block], set[int], set[int]]] = []
    for block in group:
        for matching, rows, cols in matchings:
            if block.row not in rows and block.col not in cols:
                matching.append(block)
                rows.add(block.row)
                cols.add(block.col)
                break
        else:
            matchings.append(([block], {block.row}, {block.col}))
    return [Key(tuple(matching)) for matching, _, _ in matchings]


def build_dictionary(blocks: list[Block], protocol: Protocol) -> list[Key]:
    """Group blocks into keys according to the selected protocol."""
    if protocol not in ("norm", "block"):
        raise ValueError(f"Unknown protocol: {protocol}")
    if not blocks:
        raise ValueError("The dictionary requires a nonzero Hamiltonian")

    classes: defaultdict[object, list[Block]] = defaultdict(list)
    for block in blocks:
        label = block.norm if protocol == "norm" else tuple(block.diagonal)
        classes[label].append(block)

    keys: list[Key] = []
    for group in classes.values():
        keys.extend(_match_blocks(group))
    return keys


def _score_bit(bit: int, groups: list[list[int]]) -> int:
    """Count the number of separated pairs obtained by testing one bit."""
    ones = [
        sum((position >> bit) & 1 for position in group)
        for group in groups
    ]
    return sum(
        count * (len(group) - count)
        for group, count in zip(groups, ones)
    )


def select_position_bits(blocks: list[Block], width: int) -> list[int]:
    """Greedily separate all valid row/column pairs by selected bit positions."""
    groups: list[list[int]] = [
        [block.row | (block.col << width) for block in blocks]
    ]
    remaining = list(range(2 * width))
    selected: list[int] = []

    while any(len(group) > 1 for group in groups):
        chosen = max(remaining, key=lambda bit: _score_bit(bit, groups))
        remaining.remove(chosen)
        selected.append(chosen)
        groups = [
            partition
            for group in groups
            for value in (0, 1)
            if (partition := [
                position
                for position in group
                if ((position >> chosen) & 1) == value
            ])
        ]
    return selected


def _flip_open_controls(
    circuit: QuantumCircuit, controls: list[int], pattern: int,
) -> list[int]:
    """Flip the zero controls and return the qubits that must be flipped back."""
    open_qubits = [
        qubit
        for index, qubit in enumerate(controls)
        if not ((pattern >> index) & 1)
    ]
    for qubit in open_qubits:
        circuit.x(qubit)
    return open_qubits


def controlled_x(
    circuit: QuantumCircuit, controls: list[int], target: int, pattern: int,
) -> None:
    """Apply X when the control list represents the little-endian pattern."""
    open_qubits = _flip_open_controls(circuit, controls, pattern)
    if controls:
        circuit.mcx(controls, target)
    else:
        circuit.x(target)
    for qubit in open_qubits:
        circuit.x(qubit)


def _xor_target_bits(
    circuit: QuantumCircuit,
    controls: list[int],
    work: list[int],
    target: int,
    pattern: int,
) -> None:
    """XOR the selected bits of target into the work register."""
    for bit, qubit in enumerate(work):
        if (target >> bit) & 1:
            controlled_x(circuit, controls, qubit, pattern)


def lookup_oracle(
    circuit: QuantumCircuit,
    keys: list[Key],
    idx: list[int],
    address: list[int],
    work: list[int],
    deletion: int,
    *,
    inverse_mapping: bool = False,
) -> None:
    """Mark valid addresses and XOR a dictionary result into a work register."""
    circuit.x(deletion)
    for number, key in enumerate(keys):
        mapping = key.mapping
        if inverse_mapping:
            mapping = {row: col for col, row in mapping.items()}
        for source, target in mapping.items():
            pattern = number | (source << len(idx))
            controls = idx + address
            controlled_x(circuit, controls, deletion, pattern)
            _xor_target_bits(circuit, controls, work, target, pattern)


def complete_permutation(mapping: dict[int, int], size: int) -> dict[int, int]:
    """Close each open path of an injective partial map into a cycle."""
    completed = {item: mapping.get(item, item) for item in range(size)}
    for start in sorted(mapping.keys() - set(mapping.values())):
        end = start
        while end in mapping:
            end = mapping[end]
        completed[end] = start
    return completed


def _gray_steps(left: int, right: int, width: int) -> list[tuple[int, int]]:
    """Return address/bit pairs along a Gray path from left to right."""
    steps: list[tuple[int, int]] = []
    position = left
    for bit in range(width):
        if ((left ^ right) >> bit) & 1:
            steps.append((position, bit))
            position ^= 1 << bit
    return steps


def _compressed_position(position: int, bit: int) -> int:
    """Delete one bit from an address and compress the remaining bits."""
    return (
        (position & ((1 << bit) - 1))
        | ((position >> (bit + 1)) << bit)
    )


def transpose_addresses(
    circuit: QuantumCircuit,
    address: list[int],
    controls: list[int],
    pattern: int,
    left: int,
    right: int,
) -> None:
    """Swap two basis labels, restoring intermediate labels on a Gray path."""
    steps = _gray_steps(left, right, len(address))
    for position, bit in steps + steps[-2::-1]:
        other = address[:bit] + address[bit + 1:]
        compressed = _compressed_position(position, bit)
        controlled_x(
            circuit,
            controls + other,
            address[bit],
            pattern | (compressed << len(controls)),
        )


def inplace_oracle(
    circuit: QuantumCircuit,
    keys: list[Key],
    idx: list[int],
    address: list[int],
    deletion: int,
) -> None:
    """Implement O2 with one deletion flag and a reversible in-place map."""
    circuit.x(deletion)
    for number, key in enumerate(keys):
        mapping = key.mapping
        for source in mapping:
            controlled_x(
                circuit,
                idx + address,
                deletion,
                number | (source << len(idx)),
            )

        permutation = complete_permutation(mapping, 1 << len(address))
        visited: set[int] = set()
        for start in permutation:
            if start in visited:
                continue
            visited.add(start)
            destination = permutation[start]
            while destination != start:
                visited.add(destination)
                transpose_addresses(
                    circuit,
                    address,
                    idx + [deletion],
                    number,
                    start,
                    destination,
                )
                destination = permutation[destination]


def prepare_keys(keys: list[Key], width: int) -> QuantumCircuit:
    """Prepare the nonnegative key amplitudes with conditional mass splits."""
    circuit = QuantumCircuit(width, name="PREP")
    mass = np.zeros(1 << width)
    mass[:len(keys)] = [key.weight for key in keys]
    for bit in reversed(range(width)):
        child_mass = mass.reshape(-1, 2, 1 << bit).sum(axis=2)
        angles = 2 * np.arctan2(
            np.sqrt(child_mass[:, 1]),
            np.sqrt(child_mass[:, 0]),
        )
        controls = list(range(bit + 1, width))
        if controls:
            circuit.append(UCRYGate(angles.tolist()), [bit] + controls)
        else:
            circuit.ry(float(angles[0]), bit)
    return circuit


@dataclass(frozen=True)
class Encoding:
    """A compiled block encoding and its register layout."""

    protocol: Protocol
    keys: list[Key]
    positions: list[int]
    alpha: float
    t: int
    r: int
    block_qubits: list[int]
    ancilla: int
    rotation_controls: list[int]
    theta_y: np.ndarray
    theta_z: np.ndarray
    before: QuantumCircuit
    after: QuantumCircuit

    def circuit(self, mode: int | None = None) -> QuantumCircuit:
        """Assemble the full circuit, or its restriction to one Fourier label."""
        width = self.before.num_qubits
        if mode is None:
            circuit = QuantumCircuit(
                width + self.r, name=f"encode_{self.protocol}"
            )
            controls = self.rotation_controls + list(range(width, width + self.r))
            theta_y = self.theta_y.ravel()
            theta_z = self.theta_z.ravel()
        else:
            if not 0 <= mode < 1 << self.r:
                raise ValueError("Fourier label is out of range")
            circuit = QuantumCircuit(
                width, name=f"encode_{self.protocol}_mode_{mode}"
            )
            controls = self.rotation_controls
            theta_y = self.theta_y[mode]
            theta_z = self.theta_z[mode]

        circuit.compose(self.before, qubits=range(width), inplace=True)
        if controls:
            register = [self.ancilla] + controls
            circuit.append(UCRYGate(theta_y.tolist()), register)
            circuit.append(UCRZGate(theta_z.tolist()), register)
        else:
            circuit.ry(float(theta_y[0]), self.ancilla)
            circuit.rz(float(theta_z[0]), self.ancilla)
        circuit.compose(self.after, qubits=range(width), inplace=True)
        return circuit


def _norm_layout(
    width: int,
    t: int,
) -> tuple[list[int], list[int], list[int], int, int]:
    """Return row/column registers and ancilla indices for protocol 1."""
    reverse_deletion = width + 1
    row = list(range(width + 2, width + 2 + t))
    col = list(range(width + 2 + t, width + 2 + 2 * t))
    return row, col, row + col, reverse_deletion, col[-1] + 1


def _addressed_blocks(
    blocks: list[Block],
    positions: list[int],
    t: int,
) -> list[tuple[int, Block]]:
    """Project each block position onto the selected control bits."""
    addressed = []
    for block in blocks:
        pair = block.row | (block.col << t)
        address = sum(
            ((pair >> bit) & 1) << offset
            for offset, bit in enumerate(positions)
        )
        addressed.append((address, block))
    return addressed


def build_encoding(
    model: Hamiltonian,
    protocol: Protocol,
    *,
    all_position_bits: bool = False,
) -> Encoding:
    """Build the block encoding for a Hamiltonian and one protocol."""
    blocks = nonzero_blocks(model)
    keys = build_dictionary(blocks, protocol)
    width = (len(keys) - 1).bit_length()
    t = (len(model.h1) - 1).bit_length()
    r = (len(model.modes) - 1).bit_length()
    alpha = sum(key.weight for key in keys)
    idx = list(range(width))
    deletion = width
    reverse_deletion = width + 1

    if protocol == "norm":
        row, col, _order, reverse_deletion, ancilla = _norm_layout(width, t)
        positions = (
            list(range(2 * t))
            if all_position_bits
            else select_position_bits(blocks, t)
        )
        controls = [(row + col)[position] for position in positions]
    else:
        col = list(range(width + 1, width + 1 + t))
        positions = []
        controls = idx
        ancilla = col[-1] + 1

    before = QuantumCircuit(ancilla + 1)
    after = QuantumCircuit(ancilla + 1)
    if idx:
        prep = prepare_keys(keys, width)
        before.append(prep.to_gate(), idx)
        after.append(prep.inverse().to_gate(), idx)

    if protocol == "norm":
        lookup_oracle(before, keys, idx, col, row, deletion)
        routing = QuantumCircuit(ancilla + 1)
        for row_qubit, col_qubit in zip(row, col):
            routing.swap(row_qubit, col_qubit)
        lookup_oracle(
            routing,
            keys,
            idx,
            col,
            row,
            reverse_deletion,
            inverse_mapping=True,
        )
        routing.compose(after, inplace=True)
        after = routing
        addressed = _addressed_blocks(blocks, positions, t)
    else:
        inplace_oracle(before, keys, idx, col, deletion)
        addressed = [
            (number, key.blocks[0])
            for number, key in enumerate(keys)
        ]

    theta_y = np.zeros((1 << r, 1 << len(controls)))
    theta_z = np.zeros_like(theta_y)
    for address, block in addressed:
        ratio = np.clip(np.abs(block.diagonal) / block.norm, 0.0, 1.0)
        theta_y[:, address] = 2 * np.arccos(ratio)
        theta_z[:, address] = -2 * np.angle(block.diagonal)

    return Encoding(
        protocol=protocol,
        keys=keys,
        positions=positions,
        alpha=alpha,
        t=t,
        r=r,
        block_qubits=col,
        ancilla=ancilla,
        rotation_controls=controls,
        theta_y=theta_y,
        theta_z=theta_z,
        before=before,
        after=after,
    )
