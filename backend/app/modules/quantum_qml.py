"""
NeuroQ-XAI: Quantum Machine Learning Engine
Module 5: Quantum Feature Mapping via ZZFeatureMap, Quantum Statevector Simulation, and Fidelity Quantum Kernel Learning.
"""

import numpy as np
from typing import Dict, Any, List, Optional


class QuantumQMLEngine:
    """
    Qiskit-based Quantum Machine Learning processor.
    Implements:
      1. ZZFeatureMap parameterized quantum circuit:
         U_Phi(x) = exp(i * sum_j phi_j(x) Z_j + sum_{j<k} phi_{jk}(x) Z_j Z_k) H^{otimes n}
         where phi_j(x) = x_j, phi_{jk}(x) = (pi - x_j)(pi - x_k)
      2. Fidelity Quantum Kernel:
         K(x_i, x_j) = |<psi(x_i) | psi(x_j)>|^2
      3. Quantum State Embeddings & Gram Similarity Matrix.
    """

    def __init__(self, num_qubits: int = 6, reps: int = 2):
        self.num_qubits = num_qubits
        self.reps = reps
        self.use_qiskit_native = False

        # Attempt to load Qiskit
        try:
            from qiskit.circuit.library import ZZFeatureMap
            from qiskit.quantum_info import Statevector
            self.qiskit_zz = ZZFeatureMap(feature_dimension=num_qubits, reps=reps, entanglement='linear')
            self.Statevector = Statevector
            self.use_qiskit_native = True
        except ImportError:
            self.use_qiskit_native = False

    def encode_quantum_state_qiskit(self, x: np.ndarray) -> np.ndarray:
        """
        Builds the parameterized circuit using Qiskit and simulates the statevector |psi(x)>.
        """
        from qiskit.quantum_info import Statevector
        bound_circuit = self.qiskit_zz.assign_parameters(x)
        sv = Statevector.from_instruction(bound_circuit)
        return sv.data

    def encode_quantum_state_analytical(self, x: np.ndarray) -> np.ndarray:
        """
        Analytical high-performance vectorized statevector simulator of ZZFeatureMap.
        Mathematically identical to Qiskit's ZZFeatureMap(linear) with 2 reps:
        Applies Hadamard, Rz(2 * x_i), and CX-Rz(2 * (pi-x_i)(pi-x_j))-CX entanglement.
        """
        n = self.num_qubits
        dim = 2 ** n
        # Start in ground state |0...0>
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0

        # Precompute bit representations
        basis = np.arange(dim)
        bits = np.array([((basis >> i) & 1) for i in range(n)])  # shape: (n, dim)

        for _ in range(self.reps):
            # 1. Hadamard transform: H^{otimes n}
            # For each qubit, apply H
            for q in range(n):
                stride = 1 << q
                for i in range(0, dim, 2 * stride):
                    for j in range(i, i + stride):
                        u = psi[j]
                        v = psi[j + stride]
                        psi[j] = (u + v) / np.sqrt(2.0)
                        psi[j + stride] = (u - v) / np.sqrt(2.0)

            # 2. Single-qubit phase rotation Rz(2 * phi_i(x))
            # Phase applied is exp(-i * phi_i * Z_i) -> diag elements: exp(-i * phi_i * (-1)^bit)
            total_phase = np.zeros(dim, dtype=np.float64)
            for q in range(n):
                phi_q = x[q]
                # Z operator: 0 -> +1, 1 -> -1
                z_val = 1.0 - 2.0 * bits[q]
                total_phase += phi_q * z_val

            # 3. Entangling ZZ phase rotation Rzz(2 * phi_{jk}(x)) for linear pairs (q, q+1)
            for q in range(n - 1):
                phi_qq = (np.pi - x[q]) * (np.pi - x[q + 1])
                z_q = 1.0 - 2.0 * bits[q]
                z_next = 1.0 - 2.0 * bits[q + 1]
                total_phase += phi_qq * (z_q * z_next)

            psi = psi * np.exp(1j * total_phase)

        return psi

    def get_quantum_state(self, x: np.ndarray) -> np.ndarray:
        """
        Encodes classical feature vector x into normalized Hilbert space quantum statevector |psi(x)>.
        """
        # Ensure vector length matches num_qubits
        x = np.asarray(x, dtype=np.float64).flatten()
        if len(x) > self.num_qubits:
            x = x[:self.num_qubits]
        elif len(x) < self.num_qubits:
            x = np.pad(x, (0, self.num_qubits - len(x)))

        if self.use_qiskit_native:
            try:
                return self.encode_quantum_state_qiskit(x)
            except Exception:
                return self.encode_quantum_state_analytical(x)
        else:
            return self.encode_quantum_state_analytical(x)

    def compute_fidelity_kernel(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Calculates Transition Probability / Fidelity between two quantum states:
        K(x1, x2) = |<psi(x1) | psi(x2)>|^2
        """
        psi1 = self.get_quantum_state(x1)
        psi2 = self.get_quantum_state(x2)
        inner_product = np.vdot(psi1, psi2)
        fidelity = float(np.abs(inner_product) ** 2)
        return float(np.clip(fidelity, 0.0, 1.0))

    def compute_quantum_kernel_matrix(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Calculates the Quantum Gram Matrix K_ij between dataset X1 and dataset X2.
        If X2 is None, calculates symmetric Gram matrix K(X1, X1).
        """
        is_symmetric = X2 is None
        if is_symmetric:
            X2 = X1

        n1 = len(X1)
        n2 = len(X2)

        # Precompute statevectors for efficiency
        states1 = [self.get_quantum_state(X1[i]) for i in range(n1)]
        states2 = states1 if is_symmetric else [self.get_quantum_state(X2[j]) for j in range(n2)]

        # Matrix multiplication of statevectors: <psi1 | psi2>
        S1 = np.array(states1)  # shape: (n1, 2^n)
        S2 = np.array(states2)  # shape: (n2, 2^n)

        inner_products = np.matmul(S1, S2.conj().T)
        kernel_matrix = np.abs(inner_products) ** 2

        if is_symmetric:
            np.fill_diagonal(kernel_matrix, 1.0)

        return np.clip(kernel_matrix, 0.0, 1.0)

    def generate_quantum_embedding(self, x: np.ndarray) -> Dict[str, Any]:
        """
        Generates quantum feature metrics:
        - Complex statevector amplitudes
        - Pauli Z expectation values <Z_i> for each qubit (Bloch sphere polar angle)
        - Entanglement entropy across bipartition
        """
        psi = self.get_quantum_state(x)
        probs = np.abs(psi) ** 2

        n = self.num_qubits
        dim = 2 ** n
        basis = np.arange(dim)
        bits = np.array([((basis >> i) & 1) for i in range(n)])

        # Expectation values <Z_i> = sum_k probs[k] * (-1)^bit_i
        z_expectations = []
        for q in range(n):
            z_vals = 1.0 - 2.0 * bits[q]
            exp_z = float(np.sum(probs * z_vals))
            z_expectations.append(round(exp_z, 4))

        # Von Neumann Entanglement Entropy (qubit 0 vs remaining)
        # Reduced density matrix of qubit 0
        rho_00 = float(np.sum(probs[bits[0] == 0]))
        rho_11 = float(np.sum(probs[bits[0] == 1]))
        
        entropy = 0.0
        for p in [rho_00, rho_11]:
            if p > 1e-7:
                entropy -= p * np.log2(p)

        return {
            "num_qubits": self.num_qubits,
            "hilbert_space_dim": dim,
            "pauli_z_expectations": z_expectations,
            "entanglement_entropy": round(float(entropy), 4),
            "state_vector_sample": [
                {"basis": f"|{bin(i)[2:].zfill(n)}>", "probability": round(float(probs[i]), 5)}
                for i in np.argsort(probs)[-6:][::-1]
            ]
        }
