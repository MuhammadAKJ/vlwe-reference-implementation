# Variety-Learning With Errors (VLWE)

A Python reference implementation of a Variety-Learning With Errors-style
public-key cryptosystem over a product of negacyclic polynomial rings.

The repository includes:

- a direct coefficient-domain implementation;
- an NTT-accelerated implementation;
- homomorphic ciphertext addition;
- NIST-aligned example parameter sets; and
- a Monte Carlo and theoretical noise-failure simulator.

> **Research prototype:** This project is for learning and experimentation.
> It has not undergone a security audit and must not be used to protect sensitive or production data.

## Overview

VLWE represents one element of the ring

```text
R_q = Z_q[x_1, ..., x_n] / <x_1^d + 1, ..., x_n^d + 1>
```

Each coordinate is a degree-`d` polynomial modulo `q`, giving a total algebraic
dimension of `N = n * d`. The implementation provides:

- key generation;
- binary message encoding and decoding;
- encryption and decryption;
- coefficient-domain ring multiplication;
- negacyclic NTT multiplication;
- vector homomorphic addition; and
- noise-growth and decryption-failure analysis.

## Repository Structure

| File | Purpose |
| --- | --- |
| `vlwe_reference_implementation.py` | Direct coefficient-domain implementation and test harness |
| `vlwe_ntt_reference_implementation.py` | NTT-accelerated implementation, benchmarks, and test harness |
| `noise_simulation.py` | Empirical and theoretical decryption-noise analysis |
| `Pipfile` | Pipenv environment and Python dependency configuration |
| `Pipfile.lock` | Locked Python environment and dependency versions |

## Parameter Sets

The example profiles are labeled to correspond with NIST-style security levels.
These labels are intended for experimentation and do not constitute a formal
security proof or a standard parameter certification.

| Profile | `n` | `d` | `N = n*d` | `q` | `sigma` |
| --- | ---: | ---: | ---: | ---: | ---: |
| VLWE-512 / Level 1 | 4 | 128 | 512 | 3329 | 3.19 |
| VLWE-768 / Level 3 | 6 | 128 | 768 | 7681 | 3.19 |
| VLWE-1024 / Level 5 | 8 | 128 | 1024 | 7681 | 3.19 |

For NTT operations, `q` must satisfy `q = 1 mod 2d`.

## Requirements

- Python 3.14, as declared in `Pipfile`
- NumPy
- Pipenv

You may use `pipenv` as defined below or install NumPy into an existing Python
environment.

## Setup

Clone the repository and enter it:

```bash
git clone <repository-url>
cd vlwe
```

Create the environment and install dependencies:

```bash
pipenv install
pipenv shell
```

Alternatively, install NumPy with pip:

```bash
python -m pip install numpy
```

## Running the Implementations

Run the direct coefficient implementation:

```bash
python vlwe_reference_implementation.py
```

Run the NTT-accelerated implementation:

```bash
python vlwe_ntt_reference_implementation.py
```

Run the noise-growth and decryption-failure simulation:

```bash
python noise_simulation.py
```

Both cryptographic scripts execute self-tests for all three parameter profiles.
They verify:

- key generation;
- encryption and decryption;
- zero bit errors for fresh ciphertexts; and
- homomorphic vector addition with XOR message semantics.

The NTT implementation also performs a 1,000-operation encryption benchmark.

## Python API

The main APIs are implemented in `VLWEEngine`.

```python
import numpy as np

from vlwe_ntt_reference_implementation import (
    PARAM_VLWE_512,
    VLWEEngine,
)

params = PARAM_VLWE_512
public_key, secret_key = VLWEEngine.keygen(params)

message = np.random.randint(
    0,
    2,
    size=(params.n, params.d),
    dtype=np.uint8,
)

ciphertext = VLWEEngine.encrypt(public_key, message, params)
decrypted = VLWEEngine.decrypt(secret_key, ciphertext, params)

assert np.array_equal(message, decrypted)
```

Add two ciphertexts with:

```python
message1 = np.random.randint(0, 2, size=(params.n, params.d), dtype=np.uint8)
message2 = np.random.randint(0, 2, size=(params.n, params.d), dtype=np.uint8)

ciphertext1 = VLWEEngine.encrypt(public_key, message1, params)
ciphertext2 = VLWEEngine.encrypt(public_key, message2, params)

ciphertext_sum = VLWEEngine.add_ciphertexts(ciphertext1, ciphertext2)
decrypted_sum = VLWEEngine.decrypt(secret_key, ciphertext_sum, params)

assert np.array_equal(message1 ^ message2, decrypted_sum)
```

## Noise Simulation

`noise_simulation.py` evaluates:

1. fresh encryption noise;
2. noise accumulated across 100 homomorphic vector additions; and
3. noise after one rescaled multiplication-depth step.

For each case, it reports:

- the simulated standard deviation;
- the number and empirical rate of failures across 200,000 trials; and
- a sub-Gaussian/union-bound estimate in log2 probability space.

The homomorphic addition noise follows the variance relationship:

```text
sigma_add = sigma * sqrt(num_adds)
```

The theoretical bound is computed over the total dimension `N = n*d`:

```text
P_fail <= 2 * N * exp(-(q/4)^2 / (2*sigma^2))
```

## Implementation Notes

- Gaussian samples are rounded to integer coefficients.
- Secrets are sampled as ternary vectors in `{-1, 0, 1}`.
- Public elements are sampled uniformly modulo `q`.
- Binary messages are encoded with a centered-scale encoding of `q // 2`.
- Decryption is based on a centered remainder and the `q/4` threshold.
- Homomorphic addition combines ciphertext components in the same ring domain.
- In the NTT implementation, multiplication is coordinate-wise in evaluation
  form and each coordinate uses a negacyclic transform.

## Limitations

- Not a production cryptographic library.
- No formal side-channel, constant-time, or memory-safety guarantees.
- No authenticated encryption or key serialization format.
- NIST security-level names are profile labels, not certified security claims.
- Multiplication support is limited by the reference implementation and
  homomorphic noise model.
- Random number generation is based on NumPy and is intended for testing.

## Contributing

Contributions should preserve the distinction between the direct and NTT
implementations and include a focused test for any cryptographic behavior,
parameter, or numerical change.

## License

No license is currently specified in this repository. Add a license before
redistributing or using this code outside an internal research context.