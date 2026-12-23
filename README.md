# Random

A modular C++23 library for reproducible, high-quality randomness. Consumers still simply write `import Random;` — the implementation is split into clean module partitions under `modules/`:

| Partition | Responsibility |
| --- | --- |
| `Random:core` | Platform RNG, `secure_zero`, `ForkSafeLock`, `rnd::math`, concepts, `Error`, `charset` |
| `Random:engines` | `SplitMix64`, `Xoshiro256StarStar`, `Xoshiro256x4`, `Pcg32`, `Philox4x32`, `ChaCha8`, `ChaCha20Rng`, `SecureEngine`, seeds, `hash_at` |
| `Random:noise` | 2D/3D Perlin, simplex, value, tileable, cellular, curl, ridged, fractal, warped, `PerlinTable`, `halton`/`halton_nd`, `r2_point`, `sobol_point` |
| `Random:ids` | `Uuid` (v4/v5/v7/v8, RFC 9562 namespaces), `UuidV7Generator`, `Ulid`, `UlidGenerator`, formatters, hashes |
| `Random:tables` | `AliasTable`, `StaticAliasTable`, `WeightedIndex` |
| `Random:dice` | `DiceSpec`, `""_dice`, `std::formatter<DiceSpec>` |
| `Random:streams` | `SlotMap`, `GenerateView`, `IntegerStream`, `RealStream`, `NormalStream`, `DistinctStream` |
| `Random:rng` | `Rng<Engine>`, `DefaultRng`, `SecureRng`, `Csprng`, `SecureBuffer`, `token_*`, `secure_*` |
| `Random:distributions` | `rnd::dist::*` distribution value objects (incl. `MultivariateNormal`, `Empirical`) |
| `Random:global` | Thread-local `global()`, `ScopedStream`, free-function wrappers, range adaptors |
| `Random:parallel` | `run_chunks`, `parallel_generate`, `simulate`, `fill_noise_2d` |
| `Random:tools` | `BasicStreamSet`, `DiceExpression`, `WeightedTable`, `Polygon`, `MeshSampler`, `permuted_index`/`inverse_permuted_index`, `Reservoir`, `PityChance`, `rendezvous_hash`/`jump_hash`/`assign_bucket`, `BasicBackoff`, `ShuffleBag`, `MarkovChain`, `SparseMarkovChain`, `StreakChance` |

Tests are similarly split into `tests/test_core.cpp`, `test_rng.cpp`, `test_dice.cpp`, `test_noise_geo.cpp`, `test_dist_misc.cpp`, `test_parallel_global.cpp`, `test_regressions.cpp`, and `test_main.cpp` (with shared helpers in `test_common.hpp`).

## Features

- **Engines:** `SplitMix64`, `Xoshiro256StarStar` (default, `+jump` / `long_jump`), `Xoshiro256x4` (`+discard` / `jump` / `long_jump` and SIMD fast paths for `reals`/`fill_bytes`), `Pcg32`, `Philox4x32`, `ChaCha8`, `ChaCha20Rng` (`Csprng` — buffered 20-round fast-key-erasure CSPRNG with immediate output zeroization, fork reseed & key wipe), `SecureEngine`, or any standard URBG.
- **`Rng<Engine>`:** integers, reals, normal/exponential/gamma/beta/triangular/Poisson/binomial/Zipf/Dirichlet/multinomial/negative-binomial/chi-squared/Student-t/hypergeometric, geometry (`on_circle`, `in_disk`, `on_sphere`, `in_ball`, `in_annulus`, `in_cone`, `in_triangle`, `in_box`, `cosine_hemisphere`, `rotation`, `poisson_disk`, `Polygon`, `MeshSampler`), choice (`choice`, `choice_ref`, `choices`), shuffle (`shuffle`, `partial_shuffle`, `permutation`), sampling (`sample` and `sample_into` with O(k) fast path, `distinct`, `distinct_indices`, `permuted_index`, `inverse_permuted_index`), weighted selection (`weighted_index`, `weighted_choice`, `weighted_choice_ref`, `weighted_sample` with O(k) heap, overflow-safe rescaling), bytes, strings (power-of-2 bitmask fast path for hex/base64/base32), passwords (static or dynamic `std::span` policies), cryptographic helpers (`csprng()`, `token_hex`, `token_base64url`, `secure_bytes`, `secure_password`, `secure_nanoid`, `secure_uuid_v4`, `secure_uuid_v7`, and free `rnd::password()` backed by `csprng()`), UUID v4/v5/v7/v8 (`parse`, `parse_any` incl. `urn:uuid:...`, `from_bytes`/`as_bytes`, `nil`, `max`, `is_rfc_variant`, `UuidV7Generator`), `Ulid` & monotonic `UlidGenerator` (16-byte binary, `from_bytes`/`as_bytes`, `""_ulid`, `once`, `after_fork`, `parse`, `timestamp`, `std::formatter` incl. `{:x}` & dynamic width, `std::hash`), NanoID, dice notation (`DiceSpec` and `DiceExpression` with unary `+/-`, round-tripping `to_string`/`std::format`, exact `DiceOdds`).
- **Distributions (`rnd::dist`):** `Uniform`, `UniformInt<T>`, `Bernoulli`, `Normal`, `TruncatedNormal` (supports `stddev == 0`), `Exponential`, `Gamma`, `Beta`, `Weibull`, `Cauchy`, `LogNormal`, `LogUniform`, `Laplace`, `Pareto`, `Rayleigh`, `Triangular`, `VonMises` (stable across all `kappa >= 0`), `Gumbel`, `Logistic`, `FisherF`, `Categorical`, `Dirichlet`, `Mixture<Dist>`, `Poisson`, `Binomial`, `Geometric`, `NegativeBinomial`, `ChiSquared`, `StudentT`, `Zipf`, `MultivariateNormal`, `Empirical`. All accept any `std::uniform_random_bit_generator` and expose `result_type`, parameter getters, and `operator==`.
- **Tools:** `AliasTable`, `StaticAliasTable`, `WeightedIndex`, `WeightedTable`, `Reservoir` (zero-copy rejection), `ShuffleBag` (`next_ref` for move-only types), `MarkovChain`, `SparseMarkovChain` (adjacency-list CSR-style), `StreakChance` (safeguarded secant/bisection), `PityChance`, `BasicBackoff<Duration>` / `Backoff` (integer or floating-point durations; full, equal, and AWS decorrelated jitter; configurable `factor` & `max_attempts`), `BasicStreamSet<Engine>` / `StreamSet` (`find`, `at`, `operator==`, iterators, `max_streams` DoS cap), `jump_hash`, `assign_bucket`, `parallel_generate`, `simulate`, `ScopedStream`, `hash_at`/`rng_at`, Sobol 2D, Halton / `halton_nd` (up to 32D), R2 sequences.
- **Range adaptors:** `v | rnd::shuffled`, `v | rnd::sampled(k)`, `v | rnd::picked` — plus explicit-RNG overloads `v | rnd::shuffled(rng)`, `v | rnd::sampled(k, rng)`, `v | rnd::picked(rng)`.
- **Noise:** Perlin (hashing and `PerlinTable`), simplex, value, tileable, cellular (2D/3D), analytic `curl_noise_2d`, ridged, fractal, warped, parallel `fill_noise_2d`.
- **Charsets (`rnd::charset`):** `digits`, `lower`, `upper`, `alpha`, `alnum`, `hex_lower`, `hex_upper`, `symbols`, `base64url`, `crockford_base32`, `base58`, `unambiguous`.
- **State:** `get_state()` / `set_state()`, checksummed text `rnd2:<engine>:<hex>:<crc32>` `save()` / `load()`, and compact little-endian binary `save_bytes()` / `load_bytes()` (with CRC-32) for built-in serializable engines.

## Requirements

| Component | Version                                            |
| --------- | -------------------------------------------------- |
| Compiler  | GCC 15+ or Clang 20+ with libc++ (MSVC is untested)|
| CMake     | 4.5 or newer                                       |
| Generator | Latest Ninja is recommended                        |

`Rng::fill(mdspan)` exists only if the standard library provides `<mdspan>`.

## Build and test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

For Clang with explicit libc++ modules manifest:

```sh
cmake -B build -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CXX_STDLIB_MODULES_JSON=/opt/homebrew/opt/llvm/lib/c++/libc++.modules.json \
  -G Ninja
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

| Option               | Default                  | Meaning                                           |
| -------------------- | ------------------------ | ------------------------------------------------- |
| `RANDOM_BUILD_TESTS` | ON for a top-level build | Build the tests                                   |
| `RANDOM_WERROR`      | ON for a top-level build | Treat warnings as errors                          |
| `RANDOM_INSTALL`     | ON for a top-level build | Generate `install()` and `find_package()` exports |
| `RANDOM_SANITIZERS`  | `""`                     | GCC/Clang sanitizers (e.g. `address,undefined`)   |

## Use in your project

Via `add_subdirectory`:

```cmake
add_subdirectory(external/Random)
target_link_libraries(my_app PRIVATE rnd::random)
```

Or after `cmake --install build --prefix /path/to/prefix`:

```cmake
find_package(Random 1.4 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE rnd::random)
```

On Windows with MinGW-w64 (if building `Random.cppm` directly without CMake), link with `-lbcrypt`. CMake links `bcrypt` automatically on `WIN32`.

Your project needs C++23 and `CMAKE_CXX_MODULE_STD ON` (or an equivalent stdlib modules manifest).

## Quick start

```cpp
import Random;
import std;

int main() {
    int d6 = rnd::integer(1, 6);          // [1, 6]
    double x = rnd::real(0.0, 10.0);      // [0, 10)
    bool hit = rnd::chance(0.25);         // 25 %

    std::vector v{1, 2, 3, 4, 5};
    rnd::shuffle(v);
    auto some = v | rnd::sampled(3);      // 3 distinct positions

    rnd::Rng<> rng{42};                   // reproducible
    if (auto sum = rng.roll("3d6+2"))     // std::expected
        std::println("{}", *sum);

    auto tn = rnd::dist::TruncatedNormal::make(0.0, 1.0, 2.0, 5.0).value();
    double tail = rng(tn);

    auto saved = rng.get_state();
    if (!rng.set_state(saved))
        return 1;

    auto token = rnd::secure().string(32, rnd::charset::base64url);
    std::println("{} {} {} {} {} {}", d6, x, hit, some.size(), tail, token);
    std::println("{}", rnd::uuid_v7());
}
```

## Errors

Functions that validate their input return `std::expected<T, rnd::Error>`. `rnd::message(error)` and `std::format` give a readable description. Allocation failures and a missing system entropy source (`SecureRng`) are reported by exceptions.

## Thread safety

Free functions use a `thread_local` generator. An `Rng` object is not synchronized: use one per thread. For reproducible parallel tasks use `rnd::ScopedStream{master, task_id}` or `rnd::stream_seed(master, task_id)`.

## Security

The default generator is **predictable**. For passwords, tokens, and keys use `rnd::csprng()`, `rnd::Csprng` (`ChaCha20Rng`), `rnd::token_hex()`, `rnd::token_base64url()`, or `rnd::secure()` / `rnd::SecureRng`. `ChaCha20Rng` uses 20-round fast-key-erasure ChaCha20 seeded from OS entropy (`BCryptGenRandom` on Windows), re-seeds automatically across `fork()` via a lock-free async-signal-safe epoch, and wipes key material on destruction. Neither `ChaCha20Rng` nor `ChaCha8` has undergone a formal external cryptographic audit.

## Reproducibility

Built-in engines, `rnd::math`, and `detail::mul` (no FMA contraction) produce identical IEEE-754 `float`/`double` bits across compilers and CPUs. Exceptions: `long double`, `Csprng`/`SecureRng`, entropy seeds, and `std::` engines' own distributions. Do not build with `-ffast-math`, `/fp:fast`, or `-ffp-contract=fast`.

## Breaking changes in 1.2

- `save()` / `load()` now use the checksummed `rnd2:<engine>:<hex>:<crc32>` format (corrupted payloads return `Error::invalid_state`).
- `seed_from()` switched from FNV-1a to an endian-independent 64-bit Wyhash-style mixer.
- `AliasTable`, `StaticAliasTable`, `WeightedIndex`, `weighted_index`, and `multinomial` now rescale finite weights whose raw sum overflows `double` (e.g. `{1e308, 1e308}`) instead of failing with `Error::invalid_weight`.
- `std::formatter<rnd::Uuid>` strictly parses `[fill][<|>|^][width][X][B]` and rejects `std::string_view` flags such as `.8` or `?`.
- `choices(empty, 0)` returns `{}` (matching `sample`/`weighted_sample`), and `ridged_noise_2d(..., octaves = 0)` returns `0` (matching `fractal_noise_2d`).
- Moved-from `AliasTable`, `Polygon`, `MeshSampler`, `ShuffleBag`, `MarkovChain`, and `SparseMarkovChain` throw `std::logic_error` on draw instead of triggering UB; `dist::Empirical::quantile` returns `NaN`.
