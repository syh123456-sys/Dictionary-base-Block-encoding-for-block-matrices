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
    row: int
    col: int
    diagonal: np.ndarray
    norm: float


@dataclass(frozen=True)
class Key:
    blocks: tuple[Block, ...]

    @property
    def weight(self) -> float:
        return self.blocks[0].norm

    @property
    def mapping(self) -> dict[int, int]:
        return {block.col: block.row for block in self.blocks}


def nonzero_blocks(model: Hamiltonian) -> list[Block]:
    blocks = []
    for row, col in zip(*np.nonzero((model.h1 != 0) | (model.h2 != 0))):
        diagonal = model.h1[row, col] * model.modes - model.h2[row, col]
        norm = float(np.max(np.abs(diagonal)))
        if norm > 0:
            blocks.append(Block(int(row), int(col), diagonal, norm))
    return blocks


def build_dictionary(blocks: list[Block], protocol: Protocol) -> list[Key]:
    if protocol not in ("norm", "block"):
        raise ValueError(f"Unknown protocol: {protocol}")
    if not blocks:
        raise ValueError("The dictionary requires a nonzero Hamiltonian")
    classes = defaultdict(list)
    for block in blocks:
        label = block.norm if protocol == "norm" else tuple(block.diagonal)
        classes[label].append(block)

    keys = []
    for group in classes.values():
        matchings = []
        for block in group:
            for matching, rows, cols in matchings:
                if block.row not in rows and block.col not in cols:
                    matching.append(block)
                    rows.add(block.row)
                    cols.add(block.col)
                    break
            else:
                matchings.append(([block], {block.row}, {block.col}))
        keys.extend(Key(tuple(matching)) for matching, _, _ in matchings)
    return keys


def select_position_bits(blocks: list[Block], width: int) -> list[int]:
    """Greedily separate all valid row/column pairs by selected bit positions."""
    groups = [[block.row | (block.col << width) for block in blocks]]
    remaining = list(range(2 * width))
    selected = []
    while any(len(group) > 1 for group in groups):
        def score(bit: int) -> int:
            ones = [sum((position >> bit) & 1 for position in group) for group in groups]
            return sum(count * (len(group) - count) for group, count in zip(groups, ones))

        chosen = max(remaining, key=score)
        remaining.remove(chosen)
        selected.append(chosen)
        groups = [
            partition
            for group in groups
            for value in (0, 1)
            if (partition := [p for p in group if ((p >> chosen) & 1) == value])
        ]
    return selected


def controlled_x(
    circuit: QuantumCircuit, controls: list[int], target: int, pattern: int,
) -> None:
    """Apply X when the control list represents the little-endian pattern."""
    open_bits = [q for index, q in enumerate(controls) if not (pattern >> index) & 1]
    for qubit in open_bits:
        circuit.x(qubit)
    if controls:
        circuit.mcx(controls, target)
    else:
        circuit.x(target)
    for qubit in open_bits:
        circuit.x(qubit)


def lookup_oracle(
    circuit: QuantumCircuit, keys: list[Key], idx: list[int], address: list[int],
    work: list[int], deletion: int, *, inverse_mapping: bool = False,
) -> None:
    """Mark invalid addresses and XOR a dictionary result into a work register."""
    circuit.x(deletion)
    for number, key in enumerate(keys):
        mapping = key.mapping
        if inverse_mapping:
            mapping = {row: col for col, row in mapping.items()}
        for source, target in mapping.items():
            pattern = number | (source << len(idx))
            controlled_x(circuit, idx + address, deletion, pattern)
            for bit, qubit in enumerate(work):
                if (target >> bit) & 1:
                    controlled_x(circuit, idx + address, qubit, pattern)


def complete_permutation(mapping: dict[int, int], size: int) -> dict[int, int]:
    """Close each open path of an injective partial map into a cycle."""
    completed = {i: mapping.get(i, i) for i in range(size)}
    for start in sorted(mapping.keys() - set(mapping.values())):
        end = start
        while end in mapping:
            end = mapping[end]
        completed[end] = start
    return completed


def transpose_addresses(
    circuit: QuantumCircuit, address: list[int], controls: list[int],
    pattern: int, left: int, right: int,
) -> None:
    """Swap two basis labels, restoring any intermediate labels on a Gray path."""
    steps = []
    position = left
    for bit in range(len(address)):
        if ((left ^ right) >> bit) & 1:
            steps.append((position, bit))
            position ^= 1 << bit
    for position, bit in steps + steps[-2::-1]:
        other = address[:bit] + address[bit + 1:]
        compressed = (position & ((1 << bit) - 1)) | ((position >> (bit + 1)) << bit)
        controlled_x(
            circuit, controls + other, address[bit],
            pattern | (compressed << len(controls)),
        )


def inplace_oracle(
    circuit: QuantumCircuit, keys: list[Key], idx: list[int], address: list[int],
    deletion: int,
) -> None:
    """Implement O2 with one deletion flag and a reversible in-place map."""
    circuit.x(deletion)
    for number, key in enumerate(keys):
        mapping = key.mapping
        for source in mapping:
            controlled_x(circuit, idx + address, deletion, number | (source << len(idx)))

        permutation = complete_permutation(mapping, 1 << len(address))
        visited = set()
        for start in permutation:
            if start in visited:
                continue
            visited.add(start)
            destination = permutation[start]
            while destination != start:
                visited.add(destination)
                transpose_addresses(circuit, address, idx + [deletion], number, start, destination)
                destination = permutation[destination]


def prepare_keys(keys: list[Key], width: int) -> QuantumCircuit:
    """Prepare the nonnegative key amplitudes with conditional mass splits."""
    circuit = QuantumCircuit(width, name="PREP")
    mass = np.zeros(1 << width)
    mass[:len(keys)] = [key.weight for key in keys]
    for bit in reversed(range(width)):
        child_mass = mass.reshape(-1, 2, 1 << bit).sum(axis=2)
        angles = 2 * np.arctan2(np.sqrt(child_mass[:, 1]), np.sqrt(child_mass[:, 0]))
        controls = list(range(bit + 1, width))
        if controls:
            circuit.append(UCRYGate(angles.tolist()), [bit] + controls)
        else:
            circuit.ry(float(angles[0]), bit)
    return circuit


@dataclass(frozen=True)
class Encoding:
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
            circuit = QuantumCircuit(width + self.r, name=f"encode_{self.protocol}")
            controls = self.rotation_controls + list(range(width, width + self.r))
            theta_y, theta_z = self.theta_y.ravel(), self.theta_z.ravel()
        else:
            if not 0 <= mode < 1 << self.r:
                raise ValueError("Fourier label is out of range")
            circuit = QuantumCircuit(width, name=f"encode_{self.protocol}_mode_{mode}")
            controls = self.rotation_controls
            theta_y, theta_z = self.theta_y[mode], self.theta_z[mode]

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


def build_encoding(
    model: Hamiltonian, protocol: Protocol, *, all_position_bits: bool = False,
) -> Encoding:
    blocks = nonzero_blocks(model)
    keys = build_dictionary(blocks, protocol)
    w = (len(keys) - 1).bit_length()
    t = (len(model.h1) - 1).bit_length()
    r = (len(model.modes) - 1).bit_length()
    alpha = sum(key.weight for key in keys)
    idx = list(range(w))
    deletion = w
    positions = []
    if protocol == "norm":
        reverse_deletion = w + 1
        row = list(range(w + 2, w + 2 + t))
        col = list(range(w + 2 + t, w + 2 + 2 * t))
        positions = list(range(2 * t)) if all_position_bits else select_position_bits(blocks, t)
        controls = [(row + col)[position] for position in positions]
    else:
        col = list(range(w + 1, w + 1 + t))
        controls = idx
    ancilla = col[-1] + 1
    before = QuantumCircuit(ancilla + 1)
    after = QuantumCircuit(ancilla + 1)
    if idx:
        prep = prepare_keys(keys, w)
        before.append(prep.to_gate(), idx)
        after.append(prep.inverse().to_gate(), idx)

    if protocol == "norm":
        lookup_oracle(before, keys, idx, col, row, deletion)
        routing = QuantumCircuit(ancilla + 1)
        for row_qubit, col_qubit in zip(row, col):
            routing.swap(row_qubit, col_qubit)
        lookup_oracle(routing, keys, idx, col, row, reverse_deletion, inverse_mapping=True)
        routing.compose(after, inplace=True)
        after = routing
        addressed = []
        for block in blocks:
            pair = block.row | (block.col << t)
            address = sum(((pair >> bit) & 1) << offset for offset, bit in enumerate(positions))
            addressed.append((address, block))
    else:
        inplace_oracle(before, keys, idx, col, deletion)
        addressed = [(number, key.blocks[0]) for number, key in enumerate(keys)]

    theta_y = np.zeros((1 << r, 1 << len(controls)))
    theta_z = np.zeros_like(theta_y)
    for address, block in addressed:
        ratio = np.clip(np.abs(block.diagonal) / block.norm, 0.0, 1.0)
        theta_y[:, address] = 2 * np.arccos(ratio)
        theta_z[:, address] = -2 * np.angle(block.diagonal)
    return Encoding(
        protocol, keys, positions, alpha, t, r, col, ancilla, controls,
        theta_y, theta_z, before, after,
    )
