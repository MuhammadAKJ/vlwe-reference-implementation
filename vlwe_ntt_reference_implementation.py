import numpy as np
import time
from dataclasses import dataclass
from typing import Tuple, Dict

@dataclass
class VLWEParameters:
    """Configuration class for Variety-Learning With Errors (VLWE) parameter sets."""
    name: str
    n: int        # Number of coordinate variables x_1, ..., x_n
    d: int        # Polynomial degree per coordinate (defining poly x_i^d + 1)
    q: int        # Prime modulus (satisfies q = 1 mod 2d for NTT compatibility)
    sigma: float  # Gaussian noise standard deviation

    @property
    def N(self) -> int:
        return self.n * self.d

# Standardized NIST-Aligned Parameter Sets
PARAM_VLWE_512  = VLWEParameters("VLWE-512 (NIST Level 1)",  n=4, d=128, q=3329, sigma=3.19)
PARAM_VLWE_768  = VLWEParameters("VLWE-768 (NIST Level 3)",  n=6, d=128, q=7681, sigma=3.19)
PARAM_VLWE_1024 = VLWEParameters("VLWE-1024 (NIST Level 5)", n=8, d=128, q=7681, sigma=3.19)


def find_primitive_root(d: int, q: int) -> int:
    """Finds a primitive 2d-th root of unity psi modulo q (where psi^(2d) = 1 mod q, psi^d = -1 mod q)."""
    assert (q - 1) % (2 * d) == 0, f"q={q} is not NTT-friendly for d={d}"
    g = 2
    while True:
        psi = pow(g, (q - 1) // (2 * d), q)
        if pow(psi, d, q) == q - 1:
            return psi
        g += 1


class NegacyclicNTT:
    """
    Number Theoretic Transform (NTT) engine for negacyclic polynomial rings:
        R_q^(i) = Z_q[x_i] / <x_i^d + 1>
    Accelerates negacyclic polynomial multiplication via NTT domain representation.
    """
    _cache: Dict[Tuple[int, int], 'NegacyclicNTT'] = {}

    @classmethod
    def get_instance(cls, d: int, q: int) -> 'NegacyclicNTT':
        key = (d, q)
        if key not in cls._cache:
            cls._cache[key] = cls(d, q)
        return cls._cache[key]

    def __init__(self, d: int, q: int):
        self.d = d
        self.q = q
        self.psi = find_primitive_root(d, q)
        self.psi_inv = pow(self.psi, q - 2, q)
        self.omega = (self.psi * self.psi) % q
        self.omega_inv = pow(self.omega, q - 2, q)
        self.d_inv = pow(d, q - 2, q)

        # Precompute power vectors
        self.psi_powers = np.array([pow(self.psi, j, q) for j in range(d)], dtype=np.int64)
        self.psi_inv_powers = np.array([pow(self.psi_inv, j, q) for j in range(d)], dtype=np.int64)

        # Transformation matrices for length-d NTT
        j_coords = np.arange(d)
        k_coords = np.arange(d)
        JK = np.outer(k_coords, j_coords)
        
        self.W = np.power(self.omega, JK, dtype=object) % q
        self.W = self.W.astype(np.int64)

        self.W_inv = np.power(self.omega_inv, JK, dtype=object) % q
        self.W_inv = (self.W_inv * self.d_inv) % q
        self.W_inv = self.W_inv.astype(np.int64)

    def forward(self, poly: np.ndarray) -> np.ndarray:
        """Forward NTT: Maps polynomial coeffs in Z_q[x]/(x^d+1) into the NTT evaluation domain."""
        scaled = (poly * self.psi_powers) % self.q
        return np.dot(self.W, scaled) % self.q

    def inverse(self, ntt_repr: np.ndarray) -> np.ndarray:
        """Inverse NTT: Maps NTT evaluation vectors back to polynomial coefficient form."""
        scaled = np.dot(self.W_inv, ntt_repr) % self.q
        return (scaled * self.psi_inv_powers) % self.q


class CoordinateRingElement:
    """
    Represents an element in the multi-variable quotient ring:
        R_q = Z_q[x_1, ..., x_n] / <x_1^d + 1, ..., x_n^d + 1>
    Stored as an (n, d) integer matrix modulo q in coefficient or NTT domain.
    """
    def __init__(self, data: np.ndarray, q: int, is_ntt: bool = False):
        self.data = np.mod(data, q).astype(np.int64)
        self.n, self.d = self.data.shape
        self.q = q
        self.is_ntt = is_ntt
        self.ntt_engine = NegacyclicNTT.get_instance(self.d, self.q)

    def to_ntt(self) -> 'CoordinateRingElement':
        """Converts coefficient representation to NTT domain."""
        if self.is_ntt:
            return self
        ntt_data = np.array([self.ntt_engine.forward(self.data[i]) for i in range(self.n)])
        return CoordinateRingElement(ntt_data, self.q, is_ntt=True)

    def to_coeffs(self) -> 'CoordinateRingElement':
        """Converts NTT domain representation back to coefficient domain."""
        if not self.is_ntt:
            return self
        coeff_data = np.array([self.ntt_engine.inverse(self.data[i]) for i in range(self.n)])
        return CoordinateRingElement(coeff_data, self.q, is_ntt=False)

    @classmethod
    def sample_uniform(cls, n: int, d: int, q: int) -> 'CoordinateRingElement':
        data = np.random.randint(0, q, size=(n, d), dtype=np.int64)
        return cls(data, q, is_ntt=False)

    @classmethod
    def sample_gaussian(cls, n: int, d: int, q: int, sigma: float) -> 'CoordinateRingElement':
        data = np.round(np.random.normal(0, sigma, size=(n, d))).astype(np.int64)
        return cls(data, q, is_ntt=False)

    @classmethod
    def sample_ternary(cls, n: int, d: int, q: int) -> 'CoordinateRingElement':
        data = np.random.choice([-1, 0, 1], size=(n, d), p=[0.25, 0.50, 0.25]).astype(np.int64)
        return cls(data, q, is_ntt=False)

    def __add__(self, other: 'CoordinateRingElement') -> 'CoordinateRingElement':
        assert self.is_ntt == other.is_ntt, "Domain mismatch for addition"
        return CoordinateRingElement(self.data + other.data, self.q, is_ntt=self.is_ntt)

    def __sub__(self, other: 'CoordinateRingElement') -> 'CoordinateRingElement':
        assert self.is_ntt == other.is_ntt, "Domain mismatch for subtraction"
        return CoordinateRingElement(self.data - other.data, self.q, is_ntt=self.is_ntt)

    def __mul__(self, other: 'CoordinateRingElement') -> 'CoordinateRingElement':
        """
        Multiplies elements in R_q coordinate-wise across all n variables.
        If both elements are in NTT domain, performs O(d) pointwise multiplication.
        """
        a = self.to_ntt()
        b = other.to_ntt()
        res_ntt = (a.data * b.data) % self.q
        return CoordinateRingElement(res_ntt, self.q, is_ntt=True)


class VLWEEngine:
    """
    Core cryptographic engine for Variety-Learning With Errors (VLWE) with NTT Acceleration.
    """

    @staticmethod
    def keygen(params: VLWEParameters) -> Tuple[Tuple[CoordinateRingElement, CoordinateRingElement], CoordinateRingElement]:
        s = CoordinateRingElement.sample_ternary(params.n, params.d, params.q).to_ntt()
        A = CoordinateRingElement.sample_uniform(params.n, params.d, params.q).to_ntt()
        e = CoordinateRingElement.sample_gaussian(params.n, params.d, params.q, params.sigma).to_ntt()
        
        # Public Key b = A * s + e (computed entirely in NTT domain)
        b = (A * s) + e
        return (A, b), s

    @staticmethod
    def encode(msg: np.ndarray, params: VLWEParameters) -> CoordinateRingElement:
        scale = params.q // 2
        data = msg.astype(np.int64) * scale
        return CoordinateRingElement(data, params.q, is_ntt=False).to_ntt()

    @staticmethod
    def decode(ring_elem: CoordinateRingElement, params: VLWEParameters) -> np.ndarray:
        # Convert back to coefficient domain for centered threshold decoding
        coeffs = ring_elem.to_coeffs().data
        half_q = params.q / 2.0
        centered = np.where(coeffs > half_q, coeffs - params.q, coeffs)
        decoded_bits = (np.abs(centered) > (params.q / 4.0)).astype(np.uint8)
        return decoded_bits

    @staticmethod
    def encrypt(pk: Tuple[CoordinateRingElement, CoordinateRingElement], 
                msg: np.ndarray, 
                params: VLWEParameters) -> Tuple[CoordinateRingElement, CoordinateRingElement]:
        A_ntt, b_ntt = pk

        r_ntt = CoordinateRingElement.sample_ternary(params.n, params.d, params.q).to_ntt()
        e1_ntt = CoordinateRingElement.sample_gaussian(params.n, params.d, params.q, params.sigma).to_ntt()
        e2_ntt = CoordinateRingElement.sample_gaussian(params.n, params.d, params.q, params.sigma).to_ntt()

        encoded_m_ntt = VLWEEngine.encode(msg, params)
        u_ntt = (A_ntt * r_ntt) + e1_ntt
        v_ntt = (b_ntt * r_ntt) + e2_ntt + encoded_m_ntt
        return u_ntt, v_ntt

    @staticmethod
    def decrypt(sk_ntt: CoordinateRingElement, 
                ciphertext: Tuple[CoordinateRingElement, CoordinateRingElement], 
                params: VLWEParameters) -> np.ndarray:
        u_ntt, v_ntt = ciphertext
        w_ntt = v_ntt - (u_ntt * sk_ntt)
        return VLWEEngine.decode(w_ntt, params)

    @staticmethod
    def add_ciphertexts(c1: Tuple[CoordinateRingElement, CoordinateRingElement],
                        c2: Tuple[CoordinateRingElement, CoordinateRingElement]) -> Tuple[CoordinateRingElement, CoordinateRingElement]:
        u1, v1 = c1
        u2, v2 = c2
        return (u1 + u2, v1 + v2)


if __name__ == "__main__":
    print("=" * 85)
    print("   VARIETY-LEARNING WITH ERRORS (VLWE) NTT-ACCELERATED REFERENCE IMPLEMENTATION")
    print("=" * 85)

    for p in [PARAM_VLWE_512, PARAM_VLWE_768, PARAM_VLWE_1024]:
        print(f"\n--- Testing Parameter Set: {p.name} ---")
        print(f"  Dimension (n={p.n}, d={p.d}) -> Total N={p.N} | Modulus q={p.q} | Noise σ={p.sigma}")
        
        pk, sk = VLWEEngine.keygen(p)
        msg = np.random.randint(0, 2, size=(p.n, p.d), dtype=np.uint8)
        
        # Test basic encryption/decryption
        ctx = VLWEEngine.encrypt(pk, msg, p)
        dec_msg = VLWEEngine.decrypt(sk, ctx, p)
        assert np.array_equal(msg, dec_msg), f"Decryption failed for {p.name}"
        print(f"  [✓] NTT KeyGen, Encrypt, Decrypt: SUCCESS (Bit Errors: 0/{p.N})")

        # Test vector homomorphic addition
        msg2 = np.random.randint(0, 2, size=(p.n, p.d), dtype=np.uint8)
        ctx2 = VLWEEngine.encrypt(pk, msg2, p)
        ctx_sum = VLWEEngine.add_ciphertexts(ctx, ctx2)
        dec_sum = VLWEEngine.decrypt(sk, ctx_sum, p)
        assert np.array_equal(msg ^ msg2, dec_sum), f"Homomorphic addition failed for {p.name}"
        print(f"  [✓] Vector Homomorphic Addition (m1 XOR m2): SUCCESS")

        # Speed benchmark
        N_ops = 1000
        t0 = time.perf_counter()
        for _ in range(N_ops):
            _ = VLWEEngine.encrypt(pk, msg, p)
        t_encrypt = (time.perf_counter() - t0) / N_ops * 1000
        print(f"  [⚡ Benchmark] Average NTT Encryption Time: {t_encrypt:.3f} ms / op")

    print("\n" + "=" * 85)
    print(" All VLWE NTT-Accelerated Reference Implementation Tests Passed Successfully!")
    print("=" * 85)
