import numpy as np 
import math

class VLWENoiseSimulator:
    """
    simulation environment for variety-base learingn with errors (vlwe) noise expansion
    and decryption failure estimation under nist pqc security targets"""

    def __init__(self, name, n, d, q, sigma, num_trials=200000):
        self.name = name
        self.n = n
        self.d = d
        self.N = n * d
        self.q = q
        self.sigma = sigma
        self.num_trials = num_trials
        self.threshold = q / 4.0

    def sample_gaussian_noise(self, sigma_target):
        """sample error vectors accross N dimensions from discrete Gaussian distribution"""
        return np.random.normal(0, sigma_target, size=(self.num_trials, self.N))

    def compute_log2_tail_bound(self, sigma_final):
        """
        calculates the theoretical upper bound on failure probability P_fail using sub-Gausssian tail
        bounds and union bound over N coordinates: P_fail <= 2 * N * exp(-(q/4)^2 / (2*sigma_final^2))
        returns result in log2 space (example: -128 means P_fail <= 2 ^ -128)
        """
        if sigma_final <= 0:
            return -math.inf

        exponent_ln = - (self.threshold ** 2 ) / (2.0 * (sigma_final ** 2))
        log2_union = math.log2(2 * self.N)
        log2_exp = exponent_ln * math.log2(math.e)
        return log2_union + log2_exp

    def run_simulation(self, num_adds=100):
        print(f"\n==================================================================================")
        print(f" Configuration: {self.name}") 
        print(f" Dimension: n={self.n}, d={self.d} -&gt; Total Algebraic Dimension N={self.N}") 
        print(f" Modulus q={self.q} | Failure Threshold q/4={self.threshold:.2f} | Initial σ={self.sigma:.2f}") 
        print(f"==================================================================================")

        # 1. fresh encryption error distribution
        e_fresh = self.sample_gaussian_noise(self.sigma)
        max_norms_fresh = np.max(np.abs(e_fresh), axis=1)
        fails_fresh = np.sum(max_norms_fresh >= self.threshold)
        log2_p_fresh = self.compute_log2_tail_bound(self.sigma)

        print(f"[1] Fresh Encryption:") 
        print(f" - Noise Std Dev σ: {self.sigma:.4f}") 
        print(f" - Empirical Failures ({self.num_trials:,} trials): {fails_fresh} (Rate: {fails_fresh/self.num_trials:.2e})") 
        print(f" - Theoretical Tail Bound log2(P_fail): 2^{log2_p_fresh:.1f}")

        # 2. homomorphic vector addition (100 sequential additions)
        # Var(sum) = num_adds * sigma^2 -> sigma_adds = sigma * sqrt(num_adds)
        sigma_adds = self.sigma * math.sqrt(num_adds)
        e_adds = self.sample_gaussian_noise(sigma_adds)
        max_norms_adds = np.max(np.abs(e_adds), axis=1)
        fails_adds = np.sum(max_norms_adds >= self.threshold)
        log2_p_adds = self.compute_log2_tail_bound(sigma_adds)

        print(f"\n[2] Homomorphic Vector Addition ({num_adds} Additions):") 
        print(f" - Accumulated Noise Std Dev σ_add: {sigma_adds:.4f}") 
        print(f" - Empirical Failures ({self.num_trials:,} trials): {fails_adds} (Rate: {fails_adds/self.num_trials:.2e})") 
        print(f" - Theoretical Tail Bound log2(P_fail): 2^{log2_p_adds:.1f}")

        # 3. rescaled homomorphic multiplication (1 depth step)
        # multiplication ring expansion factor gamma = sqrt(d)
        rescaling_factor = math.sqrt(self.d) * 1.5
        sigma_mult_rescaled = self.sigma * rescaling_factor 
        e_mult = self.sample_gaussian_noise(sigma_mult_rescaled)
        max_norms_mult = np.max(np.abs(e_mult), axis=1)
        fails_mult = np.sum(max_norms_mult >= self.threshold)
        log2_p_mult = self.compute_log2_tail_bound(sigma_mult_rescaled)

        print(f"\n[3] Rescaled Homomorphic Vector Multiplication (Depth 1):") 
        print(f" - Rescaled Noise Std Dev σ_mult: {sigma_mult_rescaled:.4f}") 
        print(f" - Empirical Failures ({self.num_trials:,} trials): {fails_mult} (Rate: {fails_mult/self.num_trials:.2e})") 
        print(f" - Theoretical Tail Bound log2(P_fail): 2^{log2_p_mult:.1f}")

if __name__ == "__main__":
    profiles = [
        ("VLWE-512 (NIST LEVEL 1)", 4, 128, 3329, 3.19),
        ("VLWE-768 (NIST LEVEL 3)", 6, 128, 7681, 3.19),
        ("VLWE-1024 (NIST LEVEL 5)", 8, 128, 7681, 3.19),
        ]

    for name, n, d, q, sigma in profiles:
        sim = VLWENoiseSimulator(name, n, d, q, sigma, num_trials=200000)
        sim.run_simulation(num_adds=100)
