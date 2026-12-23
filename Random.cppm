// Random - modular C++23 library for reproducible, high-quality randomness.
//
// Consume via `import Random;`. Implementation is organized into module
// partitions under `modules/`:
//   Random:core          - platform RNG, secure zero, ForkSafeLock, rnd::math, concepts, Error, charset
//   Random:engines       - SplitMix64, Xoshiro256StarStar, Xoshiro256x4, Pcg32, Philox4x32, ChaCha8/20, seeds
//   Random:noise         - 2D/3D Perlin, simplex, value, tileable, cellular, curl, ridged, fractal, QMC sequences
//   Random:ids           - Uuid (v4/v5/v7/v8), UuidV7Generator, Ulid, UlidGenerator, formatters, hashes
//   Random:tables        - AliasTable, StaticAliasTable, WeightedIndex
//   Random:dice          - DiceSpec, ""_dice, std::formatter<DiceSpec>
//   Random:streams       - SlotMap, GenerateView, Integer/Real/Normal/DistinctStream
//   Random:rng           - Rng<Engine>, DefaultRng, SecureRng, Csprng, SecureBuffer, token/secure helpers
//   Random:distributions - rnd::dist::* distribution value objects
//   Random:global        - thread-local global(), ScopedStream, free wrappers, range adaptors
//   Random:parallel      - run_chunks, parallel_generate, simulate, fill_noise_2d
//   Random:tools         - BasicStreamSet, DiceExpression, WeightedTable, Polygon, MeshSampler,
//                          permuted_index, Reservoir, PityChance, rendezvous/jump_hash, BasicBackoff,
//                          ShuffleBag, MarkovChain, SparseMarkovChain, StreakChance

export module Random;

export import :core;
export import :engines;
export import :noise;
export import :ids;
export import :tables;
export import :dice;
export import :streams;
export import :rng;
export import :distributions;
export import :global;
export import :parallel;
export import :tools;
