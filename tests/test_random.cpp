// Self-contained tests for the Random module (no external test framework).
#include <version> // feature-test macros are not provided by `import std;`

import Random;
import std;

namespace {

int failures = 0;

void check(bool ok,
           std::source_location where = std::source_location::current()) {
  if (ok)
    return;
  ++failures;
  std::println("  FAILED at {}:{}", where.file_name(), where.line());
}

// ------------------------------------------------------------------ engines --

// Published reference outputs guard against accidental changes of the
// algorithms.
void engine_reference_values() {
  rnd::SplitMix64 sm{0};
  check(sm() == 0xE220'A839'7B1D'CDAFull);

  rnd::Xoshiro256StarStar xo;
  check(xo.set_state({1, 2, 3, 4}).has_value());
  check(xo() == 11520u);
  check(xo() == 0u);
  check(xo() == 1509978240u);

  rnd::Pcg32 pcg{42, 54};
  check(pcg() == 0xA15C'02B7u);
  check(pcg() == 0x7B47'F409u);

  rnd::ChaCha8 chacha{rnd::ChaCha8::key_type{}};
  check(chacha() == 0x2FEF'003Eu);
}

template <class E> void state_round_trip() {
  rnd::Rng<E> rng{123};
  for (int i = 0; i < 21; ++i)
    (void)rng.next_u64();
  const auto saved = rng.get_state();
  const auto expected = rng.template integers<int>(0, 1000, 50);
  check(rng.set_state(saved).has_value());
  check(rng.template integers<int>(0, 1000, 50) == expected);
}

void state_serialization() {
  state_round_trip<rnd::SplitMix64>();
  state_round_trip<rnd::Xoshiro256StarStar>();
  state_round_trip<rnd::Pcg32>();
  state_round_trip<rnd::ChaCha8>();
}

void invalid_states_are_rejected() {
  rnd::Xoshiro256StarStar xo;
  check(!xo.set_state({}).has_value());

  rnd::Pcg32 pcg;
  check(!pcg.set_state({1, 2}).has_value()); // even increment

  rnd::ChaCha8 chacha{1};
  auto state = chacha.get_state();
  state[10] = 17;
  check(!chacha.set_state(state).has_value());
  state[10] = 3; // partly consumed block with a zero counter
  check(!chacha.set_state(state).has_value());
}

template <class E> void split_is_deterministic() {
  rnd::Rng<E> a{7}, b{7};
  auto child_a = a.split();
  auto child_b = b.split();
  check(child_a.next_u64() == child_b.next_u64());
  check(a.next_u64() == b.next_u64());
  check(child_a.next_u64() != a.next_u64());
}

void split() {
  split_is_deterministic<rnd::SplitMix64>();
  split_is_deterministic<rnd::Xoshiro256StarStar>();
  split_is_deterministic<rnd::Pcg32>();
  split_is_deterministic<rnd::ChaCha8>();
  split_is_deterministic<std::mt19937>();
}

// ------------------------------------------------------------------ numbers --

void integer_and_real_bounds() {
  rnd::Rng<> rng{1};
  std::set<int> seen;
  for (int i = 0; i < 2000; ++i) {
    const int d6 = rng.integer(6, 1); // reversed bounds are allowed
    check(d6 >= 1 && d6 <= 6);
    seen.insert(d6);

    const double x = rng.real(-2.0, 3.0);
    check(x >= -2.0 && x < 3.0);

    const auto below = rng.below(10);
    check(below >= 0 && below < 10);
  }
  check(seen.size() == 6);
  check(rng.below(0) == 0);
  check(rng.real(4.0, 4.0) == 4.0);
  (void)rng.integer(std::numeric_limits<std::int64_t>::min(),
                    std::numeric_limits<std::int64_t>::max());
  check(!rng.chance(0.0));
  check(rng.chance(1.0));
}

void normal_distribution() {
  rnd::Rng<> a{9}, b{9};
  check(a.normal() == b.normal_pair()[0]);

  std::vector<double> values(100'001); // odd size covers the last half pair
  a.fill_normals(values, 10.0, 2.0);
  const auto count = static_cast<double>(values.size());
  const double mean = std::ranges::fold_left(values, 0.0, std::plus{}) / count;
  double variance = 0.0;
  for (const double v : values)
    variance += (v - mean) * (v - mean) / count;
  check(std::abs(mean - 10.0) < 0.05);
  check(std::abs(variance - 4.0) < 0.1);

  int produced = 0;
  for ([[maybe_unused]] const double v : a.normals() | std::views::take(7))
    ++produced;
  check(produced == 7);
}

// ------------------------------------------------------------------- ranges --

void choice() {
  rnd::Rng<> rng{2};
  const std::vector<int> empty;
  check(rng.choice(empty).error() == rnd::Error::empty_range);
  check(rng.choice_or(empty, 5) == 5);

  std::vector<int> items{1, 2, 3};
  const auto ref = rng.choice_ref(items);
  check(ref.has_value() && &ref->get() >= items.data() &&
        &ref->get() < items.data() + items.size());

  std::list<int> list{4, 5, 6};
  const auto it = rng.choice_iter(list);
  check(it.has_value() && **it >= 4 && **it <= 6);

  // A range whose difference type is wider than 64 bits on some libraries.
  const auto huge = std::views::iota(std::uint64_t{0},
                                     std::numeric_limits<std::uint64_t>::max());
  check(rng.choice(huge).has_value());
  check(rng.choice_iter(huge).has_value());

  const auto picks = rng.choices(items, 10);
  check(picks.has_value() && picks->size() == 10);
}

void shuffle_sample_distinct() {
  rnd::Rng<> rng{3};
  std::vector<int> v{1, 2, 3, 4, 5};
  rng.shuffle(v);
  auto sorted = v;
  std::ranges::sort(sorted);
  check(sorted == std::vector{1, 2, 3, 4, 5});

  check(rng.sample(v, 3).size() == 3);
  check(rng.sample(v, 100).size() == 5);

  const auto d = rng.distinct(1, 100, 100);
  check(std::set<int>(d.begin(), d.end()).size() == 100);
  check(rng.distinct(1, 3, 10).size() == 3);

  auto p = rng.permutation(10);
  std::ranges::sort(p);
  check(std::ranges::equal(p, std::views::iota(0uz, 10uz)));
}

void weighted() {
  rnd::Rng<> rng{4};
  const std::vector<double> weights{0.0, 1.0, 0.0, 3.0};
  const auto table = rnd::AliasTable::make(weights);
  check(table.has_value());
  for (int i = 0; i < 1000; ++i) {
    const auto index = rng.weighted_index(weights);
    check(index.has_value() && (*index == 1 || *index == 3));
    const auto aliased = (*table)(rng);
    check(aliased == 1 || aliased == 3);
  }
  check(rng.weighted_index(std::vector{0.0}).error() ==
        rnd::Error::zero_total_weight);
  check(rng.weighted_index(std::vector{-1.0}).error() ==
        rnd::Error::invalid_weight);
  check(rng.weighted_choice(std::vector{1, 2}, weights).error() ==
        rnd::Error::size_mismatch);
}

// ------------------------------------------------- strings, UUIDs and dice --

void strings_and_bytes() {
  rnd::Rng<> rng{5};
  for (const std::size_t n : {0uz, 1uz, 10uz, 15uz, 16uz, 100uz})
    check(rng.string(n).size() == n);
  check(rng.string(20, "ab").find_first_not_of("ab") == std::string::npos);
  check(rng.string(5, "").empty());
  check(rng.hex(8).size() == 16);
  check(rng.bytes(13).size() == 13);
}

void uuid() {
  using namespace rnd::literals;
  constexpr auto id = "123e4567-e89b-12d3-a456-426614174000"_uuid;
  check(std::format("{}", id) == "123e4567-e89b-12d3-a456-426614174000");
  check(std::format("{:XB}", id) == "{123E4567-E89B-12D3-A456-426614174000}");
  check(rnd::Uuid::parse(id.to_string()) == id);
  check(!rnd::Uuid::parse("nope").has_value());
  check(rnd::uuid_v4().version() == 4);

  auto previous = rnd::uuid_v7();
  for (int i = 0; i < 1000; ++i) {
    const auto next = rnd::uuid_v7();
    check(next.version() == 7 && previous < next);
    previous = next;
  }
}

void dice() {
  rnd::Rng<> rng{6};
  for (int i = 0; i < 500; ++i) {
    const auto plain = rng.roll("3d6+2");
    check(plain && *plain >= 5 && *plain <= 20);
    const auto kept = rng.roll("2d20kh1");
    check(kept && *kept >= 1 && *kept <= 20);
  }
  check(rng.roll("abc").error() == rnd::Error::parse_error);
  check(rng.roll("0d6").error() == rnd::Error::out_of_range);
  check(rng.roll("4d1!").error() == rnd::Error::out_of_range);
}

// -------------------------------------------------------------------- noise --

void noise() {
  static_assert(rnd::perlin_noise_2d(3.0, 4.0) == 0.0);
  for (int i = 0; i < 200; ++i) {
    const double x = i * 0.137, y = i * 0.291;
    for (const double v :
         {rnd::perlin_noise_2d(x, y), rnd::simplex_noise_2d(x, y),
          rnd::perlin_noise_3d(x, y, x), rnd::simplex_noise_3d(x, y, x),
          rnd::fractal_noise_2d(x, y)})
      check(v >= -1.0 && v <= 1.0);
  }

  // Stateful functors are used in place, not copied.
  int calls = 0;
  auto counting = [calls_here = 0, &calls](double, double,
                                           std::uint64_t) mutable {
    calls = ++calls_here;
    return 0.5;
  };
  (void)rnd::fractal_noise_2d(1.0, 2.0, counting);
  (void)rnd::fractal_noise_2d(1.0, 2.0, counting);
  check(calls == 8);
}

// ------------------------------------------------------- tools and globals --

void bag_and_chain() {
  auto bag = rnd::ShuffleBag<int>::make({1, 2, 3});
  check(bag.has_value());
  std::set<int> dealt;
  for (int i = 0; i < 3; ++i)
    dealt.insert(bag->next());
  check(dealt.size() == 3);

  auto chain = rnd::MarkovChain::make({{0.0, 1.0}, {0.0, 0.0}});
  check(chain.has_value());
  check(chain->next() == 1);
  check(chain->next() == 1); // a zero row is absorbing
}

void global_seeding() {
  rnd::seed_all_threads(99);
  const auto first = rnd::global().next_u64();
  rnd::seed_all_threads(99);
  check(rnd::global().next_u64() == first);
  check(rnd::secure().string(32).size() == 32);
}

#ifdef __cpp_lib_mdspan
void fill_mdspan() {
  std::array<double, 6> left{}, right{};
  rnd::Rng<> a{1}, b{1};
  a.fill(std::mdspan<double, std::dextents<int, 2>, std::layout_left>{
      left.data(), 2, 3});
  b.fill(std::mdspan<double, std::dextents<int, 2>>{right.data(), 3, 2});
  check(left == right); // both layouts are filled in memory order
}
#endif

} // namespace

int main() {
  using Test = std::pair<std::string_view, void (*)()>;
  const std::vector<Test> tests{
      {"engine reference values", engine_reference_values},
      {"state serialization", state_serialization},
      {"invalid states", invalid_states_are_rejected},
      {"split", split},
      {"integer and real bounds", integer_and_real_bounds},
      {"normal distribution", normal_distribution},
      {"choice", choice},
      {"shuffle, sample, distinct", shuffle_sample_distinct},
      {"weighted choice", weighted},
      {"strings and bytes", strings_and_bytes},
      {"uuid", uuid},
      {"dice", dice},
      {"noise", noise},
      {"shuffle bag and Markov chain", bag_and_chain},
      {"global seeding", global_seeding},
#ifdef __cpp_lib_mdspan
      {"fill mdspan", fill_mdspan},
#endif
  };

  for (const auto &[name, test] : tests) {
    const int before = failures;
    test();
    std::println("[{}] {}", failures == before ? " OK " : "FAIL", name);
  }
  std::println("{} test groups, {} failed checks", tests.size(), failures);
  return failures == 0 ? 0 : 1;
}
