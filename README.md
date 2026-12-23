# Random

A single-file C++23 module for reproducible, high-quality randomness.

## Features

- **Engines:** `SplitMix64`, `Xoshiro256StarStar` (default, `+jump` / `long_jump`), `Xoshiro256x4`, `Pcg32`, `Philox4x32`, `ChaCha8`, `SecureEngine`, or any standard URBG.
- **`Rng<Engine>`:** integers, reals, normal/exponential/gamma/beta/triangular/Poisson/binomial/Zipf/Dirichlet/multinomial/negative-binomial/chi-squared/Student-t/hypergeometric, geometry (`on_circle`, `in_disk`, `on_sphere`, `in_ball`, `in_annulus`, `in_cone`, `in_triangle`, `in_box`, `cosine_hemisphere`, `rotation`, `poisson_disk`, `Polygon`, `MeshSampler`), choice (`choice`, `choice_ref`, `choices`), shuffle (`shuffle`, `partial_shuffle`, `permutation`), sampling (`sample`, `sample_into`, `distinct`, `distinct_indices`, `permuted_index`), weighted selection (`weighted_index`, `weighted_choice`, `weighted_choice_ref`, `weighted_sample`), bytes, strings, passwords (static or dynamic `std::span` policies), UUID v4/v7 (`parse`, `parse_any`, `nil`, `max`, `is_rfc_variant`, `UuidV7Generator`), ULID, NanoID, dice notation (`DiceSpec` with `to_string`/`std::format`, `DiceExpression`, exact `DiceOdds`).
- **Distributions (`rnd::dist`):** `Uniform`, `UniformInt<T>`, `Bernoulli`, `Normal`, `TruncatedNormal`, `Exponential`, `Gamma`, `Beta`, `Weibull`, `Cauchy`, `LogNormal`, `Laplace`, `Pareto`, `Rayleigh`, `Triangular`, `Poisson`, `Binomial`, `Geometric`, `NegativeBinomial`, `ChiSquared`, `StudentT`, `Zipf`, `MultivariateNormal`, `Empirical`.
- **Tools:** `AliasTable`, `StaticAliasTable`, `WeightedIndex`, `WeightedTable`, `Reservoir`, `ShuffleBag`, `MarkovChain`, `StreakChance`, `PityChance`, `Backoff` (full and equal jitter), `StreamSet`, `jump_hash`, `assign_bucket`, `parallel_generate`, `simulate`, `ScopedStream`, `hash_at`/`rng_at`, Sobol/Halton/R2 sequences.
- **Noise:** Perlin (hashing and `PerlinTable`), simplex, value, tileable, cellular (2D/3D), curl, ridged, fractal, warped, parallel `fill_noise_2d`.
- **Charsets (`rnd::charset`):** `digits`, `lower`, `upper`, `alpha`, `alnum`, `hex_lower`, `hex_upper`, `symbols`, `base64url`, `crockford_base32`, `base58`, `unambiguous`.
- **State:** `get_state()` / `set_state()` and hex `save()` / `load()` for built-in serializable engines.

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
find_package(Random 1.1 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE rnd::random)
```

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

The default generator is **predictable**. For passwords, tokens and keys use `rnd::secure()` or `rnd::SecureRng`. The ChaCha8 implementation has not been audited and provides no forward secrecy or `fork()` protection.

## Reproducibility

Built-in engines, `rnd::math`, and `detail::mul` (no FMA contraction) produce identical IEEE-754 `float`/`double` bits across compilers and CPUs. Exceptions: `long double`, `SecureRng`, entropy seeds, and `std::` engines' own distributions. Do not build with `-ffast-math`, `/fp:fast`, or `-ffp-contract=fast`.
