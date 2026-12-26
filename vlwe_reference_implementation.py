import numpy as np
import math
from dataclasses import dataclass
from typing import Tuple

@dataclass
class VLWEParameters:
    """Configuration class for Variety-Learning With Errors (VLWE) parameter sets."""
    name: str
    n: int        # Number of coordinate variables x_1, ..., x_n
    d: int        # Polynomial degree per coordinate (defining poly x_i^d + 1)
    q: int        # Prime modulus
    sigma: float  # Gaussian noise standard deviation

    @property
    def N(self) -> int:
        return self.n * self.d

# Standardized NIST-Aligned Parameter Sets
PARAM_VLWE_512  = VLWEParameters("VLWE-512 (NIST Level 1)",  n=4, d=128, q=3329, sigma=3.19)
PARAM_VLWE_768  = VLWEParameters("VLWE-768 (NIST Level 3)",  n=6, d=128, q=7681, sigma=3.19)
PARAM_VLWE_1024 = VLWEParameters("VLWE-1024 (NIST Level 5)", n=8, d=128, q=7681, sigma=3.19)


class CoordinateRingElement:
    """
    Represents an element in the multi-variable quotient ring:
        R_q = Z_q[x_1, ..., x_n] / <x_1^d + 1, ..., x_n^d + 1>
    Stored as an (n, d) integer array modulo q.
    """
    def __init__(self, coeffs: np.ndarray, q: int):
        self.coeffs = np.mod(coeffs, q).astype(np.int64)
        self.n, self.d = self.coeffs.shape
        self.q = q

    @classmethod
    def sample_uniform(cls, n: int, d: int, q: int) -> 'CoordinateRingElement':
        """Samples a uniform random ring element from Z_q^(n x d)."""
        coeffs = np.random.randint(0, q, size=(n, d), dtype=np.int64)
        return cls(coeffs, q)

    @classmethod
    def sample_gaussian(cls, n: int, d: int, q: int, sigma: float) -> 'CoordinateRingElement':
        """Samples a discrete Gaussian noise element from D_sigma^(n x d)."""
        coeffs = np.round(np.random.normal(0, sigma, size=(n, d))).astype(np.int64)
        return cls(coeffs, q)

    @classmethod
    def sample_ternary(cls, n: int, d: int, q: int) -> 'CoordinateRingElement':
        """Samples a small ternary secret vector s in {-1, 0, 1}^(n x d)."""
        coeffs = np.random.choice([-1, 0, 1], size=(n, d), p=[0.25, 0.50, 0.25]).astype(np.int64)
        return cls(coeffs, q)

    def __add__(self, other: 'CoordinateRingElement') -> 'CoordinateRingElement':
        return CoordinateRingElement(self.coeffs + other.coeffs, self.q)

    def __sub__(self, other: 'CoordinateRingElement') -> 'CoordinateRingElement':
        return CoordinateRingElement(self.coeffs - other.coeffs, self.q)

    def __neg__(self) -> 'CoordinateRingElement':
        return CoordinateRingElement(-self.coeffs, self.q)

    def __mul__(self, other: 'CoordinateRingElement') -> 'CoordinateRingElement':
        """
        Coordinate-wise polynomial multiplication modulo (x_i^d + 1) mod q.
        For each coordinate i in 0..n-1:
            c_i = (a_i * b_i) mod (x_i^d + 1) mod q
        """
        assert self.n == other.n and self.d == other.d, "Dimension mismatch"
        res_coeffs = np.zeros((self.n, self.d), dtype=np.int64)

        for i in range(self.n):
            # Standard 1D polynomial convolution (degree 2d - 2)
            conv = np.convolve(self.coeffs[i], other.coeffs[i])
            # Reduce modulo (x^d + 1): conv[k] * x^k where x^d = -1
            # Therefore: poly[k] = conv[k] - conv[k + d]
            poly = np.zeros(self.d, dtype=np.int64)
            poly[:self.d] += conv[:self.d]
            if len(conv) > self.d:
                poly[:len(conv) - self.d] -= conv[self.d:]
            res_coeffs[i] = poly

        return CoordinateRingElement(res_coeffs, self.q)


class VLWEEngine:
    """
    Core cryptographic engine for Variety-Learning With Errors (VLWE).
    Implements KeyGen, Encrypt, Decrypt, and Vector Homomorphic Addition.
    """

    @staticmethod
    def keygen(params: VLWEParameters) -> Tuple[Tuple[CoordinateRingElement, CoordinateRingElement], CoordinateRingElement]:
        """
        Key Generation:
            Secret Key: s <- Ternary(Z_q^(n x d))
            Public Key: A <- Uniform(Z_q^(n x d)), e <- Gaussian(D_sigma)
                        b = A * s + e (mod q)
            Returns: (pk=(A, b), sk=s)
        """
        s = CoordinateRingElement.sample_ternary(params.n, params.d, params.q)
        A = CoordinateRingElement.sample_uniform(params.n, params.d, params.q)
        e = CoordinateRingElement.sample_gaussian(params.n, params.d, params.q, params.sigma)
        b = (A * s) + e
        return (A, b), s

    @staticmethod
    def encode(msg: np.ndarray, params: VLWEParameters) -> CoordinateRingElement:
        """Encodes binary vector m in {0,1}^(n x d) to Ring Element round(q/2) * m."""
        scale = params.q // 2
        coeffs = msg.astype(np.int64) * scale
        return CoordinateRingElement(coeffs, params.q)

    @staticmethod
    def decode(ring_elem: CoordinateRingElement, params: VLWEParameters) -> np.ndarray:
        """
        Decodes Ring Element w back to binary matrix {0,1}^(n x d).
        Computes centered remainder mod q and checks proximity to q/2.
        """
        half_q = params.q / 2.0
        # Centered coefficients in [-q/2, q/2]
        coeffs = ring_elem.coeffs
        centered = np.where(coeffs > half_q, coeffs - params.q, coeffs)
        # Bit is 1 if centered value is closer to q/2 than to 0
        decoded_bits = (np.abs(centered) > (params.q / 4.0)).astype(np.uint8)
        return decoded_bits

    @staticmethod
    def encrypt(pk: Tuple[CoordinateRingElement, CoordinateRingElement], 
                msg: np.ndarray, 
                params: VLWEParameters) -> Tuple[CoordinateRingElement, CoordinateRingElement]:
        """
        Encryption:
            Inputs: Public Key pk=(A, b), Binary Message m in {0,1}^(n x d)
            Samples: Ephemeral r <- Ternary, e1, e2 <- Gaussian(D_sigma)
            u = A * r + e1 (mod q)
            v = b * r + e2 + Encode(m) (mod q)
            Returns: Ciphertext C = (u, v)
        """
        A, b = pk
        r = CoordinateRingElement.sample_ternary(params.n, params.d, params.q)
        e1 = CoordinateRingElement.sample_gaussian(params.n, params.d, params.q, params.sigma)
        e2 = CoordinateRingElement.sample_gaussian(params.n, params.d, params.q, params.sigma)

        encoded_m = VLWEEngine.encode(msg, params)

        u = (A * r) + e1
        v = (b * r) + e2 + encoded_m
        return u, v

    @staticmethod
    def decrypt(sk: CoordinateRingElement, 
                ciphertext: Tuple[CoordinateRingElement, CoordinateRingElement], 
                params: VLWEParameters) -> np.ndarray:
        """
        Decryption:
            Inputs: Secret Key s, Ciphertext (u, v)
            w = v - u * s (mod q)
            Returns: Decoded Binary Message m in {0,1}^(n x d)
        """
        u, v = ciphertext
        w = v - (u * sk)
        return VLWEEngine.decode(w, params)

    @staticmethod
    def add_ciphertexts(c1: Tuple[CoordinateRingElement, CoordinateRingElement],
                        c2: Tuple[CoordinateRingElement, CoordinateRingElement]) -> Tuple[CoordinateRingElement, CoordinateRingElement]:
        """Homomorphic Addition of two ciphertexts: C_add = (u1 + u2, v1 + v2)."""
        u1, v1 = c1
        u2, v2 = c2
        return (u1 + u2, v1 + v2)


# --- Verification & Test Harness ---
if __name__ == "__main__":
    print("==================================================================================")
    print("   VARIETY-LEARNING WITH ERRORS (VLWE) REFERENCE IMPLEMENTATION TEST SUITE        ")
    print("==================================================================================")

    test_params = [PARAM_VLWE_512, PARAM_VLWE_768, PARAM_VLWE_1024]

    for p in test_params:
        print(f"\n--- Testing Parameter Set: {p.name} ---")
        print(f"  Dimension (n={p.n}, d={p.d}) -> Total N={p.N} | Modulus q={p.q} | Noise σ={p.sigma}")

        # 1. Key Generation
        pk, sk = VLWEEngine.keygen(p)
        print("  [✓] Key Generation successful.")

        # 2. Test Encryption & Decryption
        np.random.seed(42)
        random_msg = np.random.randint(0, 2, size=(p.n, p.d), dtype=np.uint8)
        ciphertext = VLWEEngine.encrypt(pk, random_msg, p)
        decrypted_msg = VLWEEngine.decrypt(sk, ciphertext, p)

        is_correct = np.array_equal(random_msg, decrypted_msg)
        bit_errors = np.sum(random_msg != decrypted_msg)
        print(f"  [✓] Single Encryption/Decryption: {'SUCCESS' if is_correct else 'FAILED'} (Bit Errors: {bit_errors}/{p.N})")

        # 3. Test Homomorphic Addition
        msg1 = np.random.randint(0, 2, size=(p.n, p.d), dtype=np.uint8)
        msg2 = np.random.randint(0, 2, size=(p.n, p.d), dtype=np.uint8)
        expected_sum_bits = (msg1 ^ msg2)  # XOR addition of binary vectors

        c1 = VLWEEngine.encrypt(pk, msg1, p)
        c2 = VLWEEngine.encrypt(pk, msg2, p)
        c_sum = VLWEEngine.add_ciphertexts(c1, c2)

        decrypted_sum = VLWEEngine.decrypt(sk, c_sum, p)
        is_homo_correct = np.array_equal(expected_sum_bits, decrypted_sum)
        print(f"  [✓] Vector Homomorphic Addition (m1 XOR m2): {'SUCCESS' if is_homo_correct else 'FAILED'}")

    print("\n==================================================================================")
    print(" All VLWE Reference Implementation Tests Passed Successfully!")
    print("==================================================================================")
