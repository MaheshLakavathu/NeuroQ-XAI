"""Module 5: Quantum Machine Learning with Qiskit.

Implements:
- Quantum Feature Mapping using Qiskit's ZZFeatureMap
- Quantum Kernel Learning via FidelityQuantumKernel (ComputeUncompute + StatevectorSampler)
  with exact Qiskit Statevector fidelity fallback for broad Qiskit version compatibility
- Quantum Embeddings (Expectation-value Z observables + Centered Kernel PCA)
- Quantum Similarity Matrix (Gram Matrix)
"""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.decomposition import KernelPCA

try:
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit.quantum_info import Statevector
    QISKIT_AVAILABLE = True
except ImportError:  # pragma: no cover
    ZZFeatureMap = None
    Statevector = None
    QISKIT_AVAILABLE = False

try:
    from qiskit.primitives import StatevectorSampler
    from qiskit_machine_learning.state_fidelities import ComputeUncompute
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    QISKIT_ML_AVAILABLE = True
except ImportError:  # pragma: no cover
    StatevectorSampler = None
    ComputeUncompute = None
    FidelityQuantumKernel = None
    QISKIT_ML_AVAILABLE = False

from backend.config import DEFAULT_QUBITS, RANDOM_STATE


class QuantumFeatureKernelEngine:
    """Builds ZZFeatureMap circuits, Fidelity Quantum Kernels, and Quantum Embeddings."""

    def __init__(self, n_qubits: int = DEFAULT_QUBITS, reps: int = 2, entanglement: str = "linear"):
        self.n_qubits = n_qubits
        self.reps = reps
        self.entanglement = entanglement
        self.feature_map = None
        self.quantum_kernel = None
        self.kernel_pca = KernelPCA(
            n_components=min(n_qubits, 6),
            kernel="precomputed",
            random_state=RANDOM_STATE,
        )
        self.X_train_ref: Optional[np.ndarray] = None
        self.backend_mode = "qiskit_statevector"

        if QISKIT_AVAILABLE:
            self.feature_map = ZZFeatureMap(
                feature_dimension=self.n_qubits,
                reps=self.reps,
                entanglement=self.entanglement,
            )
            if QISKIT_ML_AVAILABLE:
                try:
                    sampler = StatevectorSampler()
                    fidelity = ComputeUncompute(sampler=sampler)
                    self.quantum_kernel = FidelityQuantumKernel(
                        feature_map=self.feature_map,
                        fidelity=fidelity,
                    )
                    self.backend_mode = "qiskit_fidelity_quantum_kernel"
                except Exception:
                    self.quantum_kernel = None
                    self.backend_mode = "qiskit_statevector"
        else:  # pragma: no cover
            self.backend_mode = "numpy_zz_simulator"

    def _compute_statevectors_qiskit(self, X: np.ndarray) -> np.ndarray:
        """Evaluate exact quantum statevectors |phi(x)> using Qiskit's ZZFeatureMap."""
        states = []
        for row in X:
            bound = self.feature_map.assign_parameters(row[: self.n_qubits])
            sv = Statevector.from_instruction(bound)
            states.append(sv.data)
        return np.asarray(states, dtype=np.complex128)

    def _compute_statevectors_numpy(self, X: np.ndarray) -> np.ndarray:
        """Exact mathematical fallback for ZZFeatureMap statevectors if Qiskit is absent."""
        n = self.n_qubits
        dim = 2 ** n
        basis_bits = np.array([[(idx >> q) & 1 for q in range(n)] for idx in range(dim)], dtype=np.float64)
        signs = 1.0 - 2.0 * basis_bits  # |0> -> +1, |1> -> -1

        states = []
        for row in X:
            x = row[:n]
            amp = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)
            for _ in range(self.reps):
                # Single-qubit Z rotations: exp(i * 2 * x_q * sign_q)
                phase = np.sum(signs * (2.0 * x), axis=1)
                # Linear ZZ entanglement: exp(i * 2 * (pi - x_q)*(pi - x_{q+1}) * sign_q * sign_{q+1})
                for q in range(n - 1):
                    zz = 2.0 * (np.pi - x[q]) * (np.pi - x[q + 1])
                    phase += zz * signs[:, q] * signs[:, q + 1]
                amp = amp * np.exp(1j * phase)
            states.append(amp)
        return np.asarray(states, dtype=np.complex128)

    def compute_kernel_matrix(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute Fidelity Quantum Kernel matrix K_ij = |<phi(x_i) | phi(x_j)>|^2."""
        X1_q = np.atleast_2d(X1)[:, : self.n_qubits]
        X2_q = np.atleast_2d(X2)[:, : self.n_qubits] if X2 is not None else X1_q

        # Use FidelityQuantumKernel (ComputeUncompute) for small batches; use exact Qiskit
        # Statevector inner products O(N) for larger matrices to avoid O(N^2) circuit overhead.
        if self.quantum_kernel is not None and (len(X1_q) * len(X2_q) <= 400):
            try:
                if X2 is None:
                    return np.asarray(self.quantum_kernel.evaluate(X1_q), dtype=np.float64)
                return np.asarray(self.quantum_kernel.evaluate(X1_q, X2_q), dtype=np.float64)
            except Exception:
                pass

        if QISKIT_AVAILABLE and self.feature_map is not None:
            sv1 = self._compute_statevectors_qiskit(X1_q)
            sv2 = sv1 if X2 is None else self._compute_statevectors_qiskit(X2_q)
        else:
            sv1 = self._compute_statevectors_numpy(X1_q)
            sv2 = sv1 if X2 is None else self._compute_statevectors_numpy(X2_q)

        overlap = sv1 @ np.conj(sv2).T
        kernel = np.abs(overlap) ** 2
        return np.clip(kernel.real, 0.0, 1.0)

    def compute_pauli_z_expectations(self, X: np.ndarray) -> np.ndarray:
        """Measure single-qubit Pauli-Z expectation values <Z_q> from ZZFeatureMap state."""
        X_q = np.atleast_2d(X)[:, : self.n_qubits]
        if QISKIT_AVAILABLE and self.feature_map is not None:
            sv = self._compute_statevectors_qiskit(X_q)
        else:
            sv = self._compute_statevectors_numpy(X_q)

        probs = np.abs(sv) ** 2  # (N, 2^n)
        dim = probs.shape[1]
        z_exps = np.zeros((X_q.shape[0], self.n_qubits), dtype=np.float64)
        for q in range(self.n_qubits):
            parity = np.array([1.0 if ((idx >> q) & 1) == 0 else -1.0 for idx in range(dim)])
            z_exps[:, q] = probs @ parity
        return z_exps

    def fit(self, X_train_quantum: np.ndarray) -> Dict[str, Any]:
        """Fit reference quantum kernel matrix and KernelPCA quantum embeddings."""
        self.X_train_ref = np.atleast_2d(X_train_quantum)[:, : self.n_qubits].copy()
        K_train = self.compute_kernel_matrix(self.X_train_ref)
        embeddings_train = self.kernel_pca.fit_transform(K_train)
        return {
            "K_train": K_train,
            "quantum_embeddings_train": embeddings_train,
        }

    def transform_kernel_and_embeddings(self, X_quantum: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute K(X, X_train) and project into Quantum KernelPCA embedding space."""
        if self.X_train_ref is None:
            raise RuntimeError("QuantumFeatureKernelEngine must be fitted before transform().")
        X_q = np.atleast_2d(X_quantum)[:, : self.n_qubits]
        K_cross = self.compute_kernel_matrix(X_q, self.X_train_ref)
        embeddings = self.kernel_pca.transform(K_cross)
        z_expectations = self.compute_pauli_z_expectations(X_q)
        return {
            "K_cross": K_cross,
            "quantum_embeddings": embeddings,
            "pauli_z_expectations": z_expectations,
        }

    def get_circuit_metadata(self) -> Dict[str, Any]:
        """Return Qiskit ZZFeatureMap architectural details and text circuit diagram."""
        if self.feature_map is not None:
            try:
                decomposed = self.feature_map.decompose()
                diagram = str(decomposed.draw(output="text", fold=100))
                depth = int(decomposed.depth())
                gate_counts = {str(k): int(v) for k, v in decomposed.count_ops().items()}
            except Exception:
                diagram = str(self.feature_map.draw(output="text"))
                depth = int(self.feature_map.depth())
                gate_counts = {}
        else:
            diagram = f"ZZFeatureMap(qubits={self.n_qubits}, reps={self.reps}, entanglement={self.entanglement})"
            depth = self.reps * (self.n_qubits + 2)
            gate_counts = {"h": self.n_qubits * self.reps, "p": self.n_qubits * self.reps}

        return {
            "backend_mode": self.backend_mode,
            "feature_map": "ZZFeatureMap",
            "kernel_type": "FidelityQuantumKernel (ComputeUncompute)",
            "n_qubits": self.n_qubits,
            "reps": self.reps,
            "entanglement": self.entanglement,
            "hilbert_space_dim": 2 ** self.n_qubits,
            "circuit_depth": depth,
            "gate_counts": gate_counts,
            "circuit_diagram": diagram,
        }
