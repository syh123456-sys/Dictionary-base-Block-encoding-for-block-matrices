# Dictionary-based block-encoding for block-sparse matrices: Section V numerical experiments

This repository reproduces the three grid instances of Section V of the paper
*Dictionary-based block-encoding for block-sparse matrices*. Each instance is
encoded in two ways: by block spectral norm (Theorem 1, `norm`) and by identical
block matrices (Theorem 2, `block`). The circuits are built with Qiskit, and the
experiment extracts the zero-ancilla projection
$M=(\langle 0^a|\otimes I)\,U\,(|0^a\rangle\otimes I)$
and compares it with the NumPy reference $\widehat H/\bar\alpha$. The object
verified is the block encoding of the discretized Hamiltonian.

## Code provenance

The code in this repository was developed with assistance from DeepSeek V4.1 flash. 

The authors reviewed all generated code and ran the numerical verification.

## Installation and running

Open Windows PowerShell in the repository directory and run, for 64-bit Python 3.12,

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe run_experiments.py --case wave-small --out results/smoke
.\.venv\Scripts\python.exe run_experiments.py --case all tidal-reference --basis-counts --out results/local
```

For Python 3.11, create the environment with `py -3.11 -m venv .venv311` and use
`.venv311` in the commands above. On Linux/macOS use `python3.12 -m venv .venv`
and `.venv/bin/python`. The pinned versions of Qiskit, Aer and NumPy provide
Windows x86-64 wheels; both Python versions were validated on Linux. The
experiments use two CPU threads by default and need neither CUDA nor a discrete
GPU. The largest full circuit has 17 qubits; a single double-precision complex
state vector occupies 2 MiB, and the process also holds compilation, circuit and
backend data. The sector mode is the appropriate default on a laptop.

The shipped `results/chapter5.csv` and `results/chapter5.json` were regenerated
on Windows 10 (10.0.26300) with Python 3.11.9, NumPy 2.4.6, Qiskit 2.5.2 and
Qiskit Aer 0.17.2 (two threads). Compared with the reference run on Python 3.12
and Qiskit 2.4.2, the logical gate and CX counts are identical; only the last
digits of the errors and timings differ. The full environment is recorded in the
`environment` field of `results/chapter5.json`.

## Reproduced results

The two wave grids use $(N_x,N_\xi)=(4,8)$ and $(8,16)$. The tidal instance uses
$(N_\theta,N_\lambda,N_\xi)=(4,16,4)$ and a single zonal wavenumber
$k_\lambda=1$, with physical dimension 48 padded to logical dimension 64. The
table below is taken from [chapter5.csv](results/chapter5.csv); the error is the
largest elementwise deviation of a normalized block,
$\max_{ij}|M_{ij}-(\widehat H/\bar\alpha)_{ij}|$.

| Instance | Protocol | Logical dimension | Non-zero blocks | Dictionary keys | $\bar\alpha$ | Full-circuit qubits | CX | Max element error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wave small | by block norm | 64 | 20 | 4 | 89.1732715 | 14 | 3,425 | `2.02e-16` |
| wave small | by identical blocks | 64 | 20 | 8 | 178.346543 | 11 | 2,300 | `7.08e-17` |
| wave large | by block norm | 256 | 44 | 4 | 979.816187 | 17 | 11,568 | `3.92e-16` |
| wave large | by identical blocks | 256 | 44 | 8 | 1959.63237 | 13 | 6,604 | `6.55e-17` |
| Laplace tidal | by block norm | 64 | 32 | 8 | 0.0154233906 | 16 | 9,640 | `9.23e-16` |
| Laplace tidal | by identical blocks | 64 | 32 | 24 | 0.0489137981 | 13 | 6,460 | `1.25e-16` |

In all three paper instances, classification by identical blocks uses a larger
$\bar\alpha$ and fewer full-circuit qubits. With `--basis-counts`, the `block`
circuit uses fewer CX gates than the `norm` circuit in the same compilation
setting. Spectral-norm errors, matrix norms, ancilla counts and gate counts are
listed in [chapter5.json](results/chapter5.json).

For the tidal case, the main experiment uses the paper's
$S_\theta D_\theta C_\theta$ continuity stencil, where
$S_\theta=\mathrm{diag}(\sec\theta)$ and
$C_\theta=\mathrm{diag}(\cos\theta)$. `tidal-reference` recomputes the
$D_\theta C_\theta$ stencil of the original scripts in the same Hamiltonian
convention. For the physical parameters used here, the spectral-norm difference
between the two Hamiltonians is `3.5370e-03`, which is 48.44% of the spectral
norm of the main Hamiltonian. When the reference divergence is replaced by the
paper's divergence, $\bar\alpha$ increases from 0.0106855884 to 0.0154233906 for
`norm` and from 0.0299625894 to 0.0489137981 for `block`.

## Code walkthrough

### 1. From the discretized equation to the verification target

The code starts from the semi-discrete evolution equation $\dot z=Az$ and uses
the Hermitian decomposition

```math
H_1=\frac{A+A^\dagger}{2},\qquad
H_2=\frac{A-A^\dagger}{2i},\qquad A=H_1+iH_2 .
```

With $w(\tau,\xi)=e^{-\xi}z(\tau)$ and $\partial_\xi w=-w$, one obtains
$\partial_\tau w=-H_1\partial_\xi w+iH_2w$. In the basis $e^{i\mu_k\xi}$,
$\partial_\xi$ acts on the Fourier coefficients as $iD_\mu$, so the $iH_2w$ term
becomes $-H_2\otimes I$ in the Hamiltonian.

The auxiliary variable $\xi$ is discretized by a Fourier spectral method on
$[-L\pi,L\pi]$, with modes ordered by $k=0,\ldots,N_\xi-1$. Setting
$\mu_k=(k-N_\xi/2)/L$ and $D_\mu=\mathrm{diag}(\mu_k)$ gives

```math
\widehat H=H_1\otimes D_\mu-H_2\otimes I,\qquad
\widehat H_{ij}=\mathrm{diag}_{k}((H_1)_{ij}\mu_k-(H_2)_{ij}).
```

Here $i,j$ are the outer block indices. $\widehat H$ is Hermitian, every non-zero
block is a complex diagonal matrix, and the block spectral norm is the largest
modulus among its diagonal entries. After constructing the circuit $U$, the code
extracts the zero-ancilla projection $M$ and verifies $\bar\alpha M=\widehat H$.
Both PDEs of Section V are verified at the level of this operator identity.

### 2. `models.py`: discretization and classical matrices

- `Hamiltonian` stores the padded generator `generator`, `h1`, `h2`, `modes` and
  the number of physical blocks. The `matrix` property builds the classical
  reference with two `np.kron` calls. The protocol circuits compute the diagonal
  entries block by block, so the verification target comes from an independent
  assembly path.
- `schrodingerize` pads the lower-right corner of the generator to the smallest
  power-of-two dimension and then computes the Hermitian decomposition and the
  spectral modes from $A=H_1+iH_2$. The padding leaves the extra rows and columns
  decoupled from the physical problem.
- `build_wave` orders the fields as $(p,\dot p)$ and constructs $A$ with block rows $(0,I)$ and $(c^2L_d,0)$, with
  $h_x=L_x/(N_x-1)$ and interior second-difference coefficients
  $(1,-2,1)/h_x^2$. Following the endpoint convention of the four reference
  scripts, the first row has non-zero coefficients $(-1,1)/h_x^2$ and the last
  row $(1,-1)/h_x^2$. The main experiments take $L_x=c=L=1$.
- `build_tidal` orders the three latitude fields as $(u,v,\eta)$ and uses the
  staggered latitudes $\theta_n=(n+1/2-N_\theta/2)h_\theta$ with
  $h_\theta=\pi/N_\theta$. The interior $D_\theta$ is a centered first
  difference, with one-sided first differences in the first and last rows. For a
  single zonal wavenumber $k_\lambda$, the centered longitude difference is
  $i\kappa$ with $\kappa=\sin(2\pi k_\lambda/N_\lambda)/(2\pi/N_\lambda)$. Here
  $k_\lambda$ is independent of the auxiliary Fourier mode $k$.

The main tidal generator uses $F=\mathrm{diag}(2\Omega\sin\theta)$,
$S=\mathrm{diag}(\sec\theta)$ and $C=\mathrm{diag}(\cos\theta)$:

```math
A=
\begin{pmatrix}
0 & F & -i\kappa S/R \\
-F & 0 & -D_\theta/R \\
-i\kappa gH S/R & -gH S D_\theta C/R & 0
\end{pmatrix}.
```

The zonal term of the continuity equation differentiates $\cos\theta\,v$ first
and then divides by $\cos\theta$ at the output latitude. With
`reference_divergence=True`, the code recomputes the spatial stencil obtained by
the original scripts before the division, in the same Hamiltonian convention.
Both tidal instances use $R=6.371\times 10^6\ \mathrm m$,
$\Omega=7.292\times10^{-5}\ \mathrm{s}^{-1}$, $g=9.81\ \mathrm{m}\,\mathrm{s}^{-2}$ and
$H=1000\ \mathrm m$. Each of $(u,v,\eta)$ has four latitude points, $A$ is padded
from $12\times12$ to $16\times16$, and after tensoring with the four auxiliary
modes, $\widehat H$ is $64\times64$; the first 48 physical basis states are
retained.

### 3. `protocols.py`: dictionary and normalization

`Block` stores the block position, the complex diagonal and the spectral norm.
`nonzero_blocks` computes $d_{ij,k}=(H_1)_{ij}\mu_k-(H_2)_{ij}$ and
$\beta_{ij}=\max_k|d_{ij,k}|$. `build_dictionary` classifies by $\beta_{ij}$ for
`norm` and by the full complex diagonal for `block`, using exact floating-point
equality. Tidal latitudes are computed from centered integer offsets so that
theoretically opposite latitudes are generated from sign-symmetric floating-point
inputs.

Each class is split deterministically by first fit into keys. Within a key, a
block row and a block column each occur at most once. This constraint makes
`Key.mapping` a partial bijection $c_\ell\colon S_c(\ell)\to S_r(\ell)$. The
pairing reproduces the key counts of the paper's instances; finding the global
minimum number of keys for arbitrary input is a separate combinatorial
optimization problem.

`Key.weight` is the norm $A_\ell>0$ of the representative block of the key, and
$\bar\alpha=\sum_\ell A_\ell$. `prepare_keys` applies conditional $R_y$ rotations
from the most significant bit downwards. If the two subtrees of a prefix have
weights $W_0,W_1$, the rotation angle is
$2\mathrm{atan2}(\sqrt{W_1},\sqrt{W_0})$. The two subtrees receive
probabilities proportional to their weights; prefixes with zero mass on both
sides keep zero amplitude. This prepares

```math
|\chi\rangle=\sum_\ell\sqrt{A_\ell/\bar\alpha}\,|\ell\rangle .
```

The inverse preparation circuit is generated from the same gates as the forward
circuit. The weights are positive real numbers, so the general-phase UNPREP of
the paper reduces to the inverse of PREP in these experiments; the complex phase
of each block is handled by the diagonal encoding.

### 4. `protocols.py`: oracles and full circuits

| Code | Purpose |
| --- | --- |
| `controlled_x` | Opens the selected zero controls by X conjugation and then flips the target on the matching computational-basis string with an MCX. The first control is the least significant bit. |
| `lookup_oracle` | Implements the table lookup needed for $O_{1,c}$ or $O_{1,r}^{\dagger}$ of Theorem 1. It first sets the deletion bit to 1, flips it back for a valid key and address, and XORs the result into a work register. |
| `complete_permutation`, `transpose_addresses` | Add an end-to-start edge to each open chain of a partial bijection and decompose the cycles into pairwise swaps of basis labels. Each label swap follows a Gray path and then undoes the intermediate swaps. |
| `inplace_oracle` | Implements $O_2$ of Theorem 2. It marks invalid columns, then applies the key- and deletion-controlled permutation; valid columns map to rows, while invalid columns keep their address and are filtered by post-selection. |
| `select_position_bits` | Searches block-position bits that distinguish valid $(i,j)$ pairs for Theorem 1. Each round selects the bit that separates the largest number of still undistinguished pairs. The deletion flag removes invalid addresses even when the projected control string equals a valid address. |
| `build_encoding`, `Encoding.circuit` | Assemble the forward and inverse circuits, record the register layout and normalization, and append the diagonal rotations in full or fixed-mode mode. |

Protocol 1 applies PREP, the forward lookup, the intra-block rotations selected by
$(i,j,k)$, a swap of the row and column registers, the inverse lookup and inverse
PREP. The forward lookup produces $c_\ell(j)=i$. After the swap, the inverse
lookup XORs $r_\ell(i)=j$ into the work register that holds the original input
column $j$, so the valid branch returns the work register to zero. The full
circuit width is $w+2+2t+r+1$, where $w$ is the number of key bits, $t$ the number
of block-index bits, $r$ the number of Fourier mode bits, and the final 1 is the
rotation ancilla.

Protocol 2 applies PREP, the in-place permutation $O_2$, the intra-block
rotations selected by $(\ell,k)$ and inverse PREP. Any valid partial bijection can
be implemented as an in-place map by cycles and Gray paths. This protocol uses
$w+1+t+r+1$ qubits, including one deletion flag and one rotation ancilla. The
lookups and permutations are compiled with Qiskit multi-controlled gates,
matching the oracle functions of the paper. The complexity derived in the paper
from parallel sparse Boolean memories applies to its circuit model; the gate
counts reported here come from the explicit implementation above.

Both protocols share the diagonal block rotation. Let $d=d_{ij,k}$ (or the
corresponding diagonal entry of the representative block), $\beta=\max_k|d_k|$,
$\rho=|d|/\beta$ and $\phi=\arg d$. The code selects rotations by address with
`UCRYGate` and `UCRZGate`:

```math
R=R_z(-2\phi)R_y(2\arccos\rho),\qquad
\langle0|R|0\rangle=\rho e^{i\phi}=d/\beta .
```

The right $R_y$ acts first, and $R_z$ adds the phase to the amplitude retained by
the projection. For $d=0$, $\rho=0$ and the corresponding zero-ancilla amplitude
vanishes. The amplitude product introduced by a valid key at the two ends of the
circuit is $A_\ell/\bar\alpha$, which multiplies $d/A_\ell$ to give the target
$d/\bar\alpha$. Unused keys have zero amplitude in PREP. Position compression
changes only the length of the control strings.

### 5. `verification.py`: bit order and coverage

The NumPy Kronecker basis order is $jN_\xi+k$, while Qiskit uses qubit 0 as the
least significant bit. Let $q_{\mathrm{col}}$ and $q_{\mathrm{mode}}$ be the starting
positions of the block and mode registers. `projection_indices` enumerates the
actual Qiskit state-vector indices in the NumPy basis order:

```math
\mathrm{index}(j,k)=(j\ll q_{\mathrm{col}})\,|\,(k\ll q_{\mathrm{mode}}) .
```

Only the bits of these two registers may be non-zero. For column $jN_\xi+k$,
`simulate_columns` first writes that basis state with X gates and then runs
Qiskit Aer on the CPU. The explicit compilation keeps native MCX gates and
expands the multiplexed rotations. The sample batch size is 4. `save_amplitudes`
returns the complex amplitudes of all zero-ancilla projection rows in one call,
which are written directly as one column. One run is one deterministic
state-vector evolution. The raw amplitudes are used after projection, preserving
the scale and phase of the block encoding.

The $k$ register only controls the multiplexed rotations in the full circuit, and
the other gates do not act on it. The circuit therefore conserves $k$; in the
default mode, the code builds the fixed-mode circuit from row $k$ of the same
angle table, traverses all block columns of that mode, and fills
`encoded[k::Nxi, k::Nxi]`. This covers all same-mode matrix elements and all
padding rows and columns; cross-mode elements vanish by the conservation
structure. The full circuit is then checked on all projected outputs of
representative inputs, including cross-mode rows. The tidal input columns
`[0, 26, 47, 63]` cover all four Fourier labels, and 63 is a padding input.
`--verification full` simulates every input column of the full circuit.

`verify` compares $E=M-\widehat H/\bar\alpha$ and reports the following metrics.

| JSON field | Definition |
| --- | --- |
| `max_abs_error` | $\max_{ij}|E_{ij}|$ |
| `relative_max_abs_error` | Largest elementwise error divided by $\max_{ij}|(\widehat H/\bar\alpha)_{ij}|$ |
| `frobenius_error`, `spectral_error` | $\| E\|_F$, $\| E\|_2$ |
| `unscaled_spectral_error` | $\bar\alpha\| E\|_2$, i.e. $\|\bar\alpha M-\widehat H\|_2$ |
| `max_padding_amplitude` | Largest projected amplitude involving a padding row or column |
| `max_full_circuit_reference_error`, `max_full_vs_sector_error` | On the same full-circuit inputs, the largest deviation from the classical target and from the sector result; filled in sector mode only |
| `full_circuit_column_count` | Number of input columns actually simulated through the full circuit |
| `verified_columns` | Number of columns of the reconstructed logical matrix |

The default acceptance requires the elementwise error, the spectral-norm error,
the padding amplitude and, when applicable, the two full-circuit spot-check
errors to be at most $10^{-10}$.

### 6. `run_experiments.py`, regression checks and outputs

- `CASES` defines the three paper instances and the reference instance with the
  old tidal stencil. `parse_args` validates the command-line options and the
  threshold.
- `evaluate` assembles the reference matrix, builds the circuit, verifies it and
  collects resource counts. It computes $\|\widehat H\|_2$ and the sum of the
  absolute values of the entries as the two normalization references;
  $\bar\alpha/\|\widehat H\|_2$ measures the amplification relative to the
  smallest possible normalization.
- `main` collects the runtime environment, the parameters and the metrics of each
  experiment and exports CSV and JSON. If both tidal stencils are run, it also
  reports $\|\widehat H_{\mathrm{paper}}-\widehat H_{\mathrm{ref}}\|_2$, the relative
  spectral-norm difference and the maximum elementwise difference.
- `test_experiments.py` checks the continuity equation with an independent scalar
  tidal stencil, the acoustic endpoint coefficients, the spectral scaling and
  $A=H_1+iH_2$. It also checks $-i\widehat H=A\otimes I$ with a purely
  skew-Hermitian generator, verifies the correctness of $O_2$ in the presence of
  open chains and the deletion bit for invalid addresses, and checks the complex
  phases and projections of both protocols against small-scale Qiskit
  `Operator` calculations.
- `requirements.txt` pins the direct dependencies. The shipped results record the
  measured Python, NumPy, Qiskit and Aer versions.

`logical_operations` and `logical_depth` count the high-level Qiskit
instructions, including composite gates such as MCX, PREP and multiplexed
rotations. `basis_u`, `basis_cx` and `basis_depth` from `--basis-counts` are
produced by compilation at optimization level 0 to the same `u/cx` basis with no
device connectivity constraints. When comparing the two implementations,
normalization and gate counts should be read together. The runtime also depends
on the host and the backend.

The two logical counts are diagnostic quantities, not a hardware-cost measure.
This code is intended for correctness verification, so it does not fully
decompose the circuit into hardware gates. In the logical counts, composite
instructions such as MCX, PREP, and multiplexed rotations are counted as single
high-level operations; in the simulation itself, MCX is kept native and the
multiplexed rotations are expanded (Section 5). A smaller `logical_operations`
or `logical_depth` therefore does not by itself imply a cheaper circuit, since
the expansion depends on the decomposition and target, and the counts are only
meaningful when comparing implementations with the same construction and gate
convention. For reference, `--basis-counts` supplies fully expanded `u/cx`
counts at optimization level 0 without device routing; these are a fixed
convention rather than an estimate for a specific hardware backend.

The shipped main results were generated on Windows 10 with Python 3.11.9,
NumPy 2.4.6, Qiskit 2.5.2 and Aer 0.17.2, and are recorded in
`results/chapter5.json`. For the six main experiments, the largest elementwise
error of the sector reconstruction is `9.226e-16`, the largest spectral-norm
error is `1.082e-15`, and the largest elementwise error of the full-circuit spot
checks relative to the classical target is `1.552e-15`. On Python 3.11.18
(Linux, the pinned versions), the wave small grid and the tidal grid were also
verified column by column for both protocols with the unsplit full circuit, with
a maximum elementwise error of `2.604e-15`; the wave large grid passed the sector
verification and the full-circuit spot checks. The two validation records are
[unsplit circuits](results/validation-python311-full.json) and
[wave large](results/validation-python311-large.json). For the main tidal
experiment, the maximum projected amplitude of the padding rows and columns is
zero in both verification modes.

### Exporting and reading results

```powershell
.\.venv\Scripts\python.exe run_experiments.py --case tidal --save-matrices --export-circuits --out results/tidal
```

```python
import numpy as np
from qiskit import qpy

with np.load("results/tidal/tidal-norm.npz") as result:
    H = result["H"]
    H_reconstructed = float(result["alpha"]) * result["encoded"]
    print("max |H_reconstructed - H| =", np.max(np.abs(H_reconstructed - H)))

with open("results/tidal/tidal-norm.qpy", "rb") as file:
    circuit, = qpy.load(file)
print(circuit.num_qubits, circuit.count_ops())
```

The NPZ file also provides the padded generator `A`, the matrices `H1`, `H2`, the
spectral nodes `mu` and the normalized target `target`. QPY stores the complete
circuit, including the precomputed angles and all oracles, and can be further
compiled and simulated.

## Command-line options

| Option | Purpose |
| --- | --- |
| `--case all` | Run the three paper grids (default). Also accepts `wave-small`, `wave-large`, `tidal`, `tidal-reference`, or several of them. |
| `--protocol norm` or `--protocol block` | Run a single protocol; the default is `both`. |
| `--verification sectors` | Verify the whole logical block mode by mode, then check all output rows for 3 or 4 representative inputs with the full circuit (default). |
| `--verification full` | Simulate every column of the full circuit, including cross-mode, physical and padding rows and columns. Runtime grows with the grid. |
| `--basis-counts` | Compile to the `u/cx` basis at optimization level 0 and report gate counts and depth. |
| `--all-position-bits` | Use all $2t$ block-position bits in the diagonal-block multiplexer of Theorem 1. |
| `--threads 2`, `--atol 1e-10` | Set the number of CPU threads and the absolute acceptance threshold. |
| `--save-matrices`, `--export-circuits` | Save the target and projected matrices as NPZ and the full circuits as QPY. |
| `--out results/local` | Select the output directory; files of the same name are overwritten. |

`chapter5.json` records the software versions, the Hamiltonian convention, the
physical parameters, and the verification and resource data. Each row of
`chapter5.csv` corresponds to one instance and protocol. If any instance fails
the threshold check, the command exits with status 1.

## Correspondence with the four original scripts

| Original script | New entry point |
| --- | --- |
| `code1_dictionary_wave.py` | `--case wave-small wave-large --protocol norm` |
| `code2_dictionary_tidal.py` | `--case tidal --protocol norm` uses the paper's divergence; `--case tidal-reference --protocol norm` uses the old one |
| `code3_blockclass_wave.py` | `--case wave-small wave-large --protocol block` |
| `code4_blockclass_tidal.py` | `--case tidal --protocol block` uses the paper's divergence; `--case tidal-reference --protocol block` uses the old one |

## References

- *Dictionary-based block-encoding for block-sparse matrices*, Theorems 1 and 2,
  Section III B, Section V and Appendix B.
- Qiskit installation, bit ordering and version information:
  [installation](https://quantum.cloud.ibm.com/docs/en/qiskit/install-qiskit) ·
  [bit ordering](https://quantum.cloud.ibm.com/docs/en/qiskit/bit-ordering) ·
  [Qiskit 2.4.2](https://pypi.org/project/qiskit/2.4.2/) ·
  [Aer 0.18.4](https://pypi.org/project/qiskit-aer/0.18.4/) ·
  [NumPy 2.3.5](https://pypi.org/project/numpy/2.3.5/)
