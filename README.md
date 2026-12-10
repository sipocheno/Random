# Random

A single-file C++23 module for everything related to randomness.

## Features

- **Engines:** `SplitMix64`, `Xoshiro256StarStar` (default), `Pcg32`, `ChaCha8`, or any standard URBG.
- **`Rng<Engine>`:** integers, reals, normal and exponential distributions, geometry, choice, shuffle, sampling, weighted choice, bytes, strings, UUID v4/v7, dice notation.
- **Tools:** `AliasTable`, `WeightedIndex`, `ShuffleBag`, `MarkovChain`.
- **Noise:** Perlin and simplex (2D/3D), fractal noise.
- **State:** save and restore with `get_state()` / `set_state()` for the built-in engines.

## Requirements

| Component | Version                                           |
| --------- | ------------------------------------------------- |
| Compiler  | GCC 15 or Clang 20 with libc++ (MSVC is untested) |
| CMake     | 4.5 or newer                                      |
| Generator | Latest ninja is recommended                       |

`Rng::fill(mdspan)` exists only if the standard library provides `<mdspan>`.

## Build and test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

For Clang, add these to the first command:

```sh
-DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS=-stdlib=libc++
```

| Option               | Default                  | Meaning                  |
| -------------------- | ------------------------ | ------------------------ |
| `RANDOM_BUILD_TESTS` | ON for a top-level build | Build the tests          |
| `RANDOM_WERROR`      | ON for a top-level build | Treat warnings as errors |

## Use in your project

```cmake
add_subdirectory(external/Random)
target_link_libraries(my_app PRIVATE rnd::random)
```

Your project needs C++23 and `CMAKE_CXX_MODULE_STD ON`.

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
    int y = rng[1, 100];

    if (auto sum = rng.roll("3d6+2"))     // std::expected
        std::println("{}", *sum);

    auto saved = rng.get_state();
    if (!rng.set_state(saved))
        return 1;

    auto token = rnd::secure().string(32, rnd::charset::base64url);
    std::println("{} {} {} {} {} {}", d6, x, hit, some.size(), y, token);
    std::println("{}", rnd::uuid_v7());
}
```

## Errors

Functions that validate their input return `std::expected<T, rnd::Error>`. `rnd::message(error)` and `std::format` give a readable description. Allocation failures and a missing system entropy source (`SecureRng`) are reported by exceptions.

## Thread safety

Free functions use a `thread_local` generator. An `Rng` object is not synchronized: use one per thread. For reproducible parallel tasks:

```cpp
rnd::Rng<> rng{rnd::stream_seed(master, task_id)};
```

## Security

The default generator is **predictable**. For passwords, tokens and keys use `rnd::secure()` or `rnd::SecureRng`. The ChaCha8 implementation has not been audited and provides no forward secrecy or `fork()` protection.

## Reproducibility

Engine outputs are fixed by their algorithms. Results of higher-level functions may change between versions of this module, and floating-point distributions may differ between math libraries.
