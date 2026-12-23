
export module Random:ids;

import std;
import :core;
import :engines;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

export namespace rnd {

// --------------------------------------------------------------------- UUID --

struct Uuid {
  std::array<std::uint8_t, 16> bytes{};

  [[nodiscard]] static constexpr Uuid nil() noexcept { return {}; }
  [[nodiscard]] static constexpr Uuid max() noexcept {
    Uuid u;
    u.bytes.fill(0xFFu);
    return u;
  }
  [[nodiscard]] constexpr bool is_nil() const noexcept {
    return *this == nil();
  }
  [[nodiscard]] constexpr bool is_max() const noexcept {
    return *this == max();
  }
  [[nodiscard]] constexpr bool is_rfc_variant() const noexcept {
    return (bytes[8] & 0xC0u) == 0x80u;
  }
  [[nodiscard]] constexpr unsigned version() const noexcept {
    return bytes[6] >> 4;
  }

  /// Writes "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" without allocating.
  constexpr void write(std::span<char, 36> out,
                       bool uppercase = false) const noexcept {
    const std::string_view digits =
        uppercase ? "0123456789ABCDEF" : "0123456789abcdef";
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      const std::size_t at = detail::uuid_hex_offset(i);
      out[at] = digits[bytes[i] >> 4];
      out[at + 1] = digits[bytes[i] & 0x0Fu];
    }
    out[8] = out[13] = out[18] = out[23] = '-';
  }

  [[nodiscard]] constexpr std::string to_string() const {
    std::array<char, 36> text{};
    write(text);
    return std::string(text.data(), text.size());
  }

  [[nodiscard]] static constexpr std::expected<Uuid, Error>
  parse(std::string_view text) noexcept {
    if (text.size() != 36)
      return std::unexpected{Error::parse_error};
    Uuid u;
    std::size_t pos = 0;
    for (std::size_t i = 0; i < 16; ++i) {
      if (pos == 8 || pos == 13 || pos == 18 || pos == 23) {
        if (text[pos] != '-')
          return std::unexpected{Error::parse_error};
        ++pos;
      }
      const int hi = detail::hex_value(text[pos]);
      const int lo = detail::hex_value(text[pos + 1]);
      if (hi < 0 || lo < 0)
        return std::unexpected{Error::parse_error};
      u.bytes[i] = static_cast<std::uint8_t>((hi << 4) | lo);
      pos += 2;
    }
    return u;
  }

  /// Parses canonical 36-char hyphenated, braced "{...}", URN "urn:uuid:...",
  /// or compact 32-hex UUID strings (case-insensitive).
  [[nodiscard]] static constexpr std::expected<Uuid, Error>
  parse_any(std::string_view text) noexcept {
    if (text.size() == 45) {
      // Case-insensitive "urn:uuid:" prefix
      constexpr std::string_view urn = "urn:uuid:";
      for (std::size_t i = 0; i < urn.size(); ++i) {
        const char c = text[i];
        const char lower = (c >= 'A' && c <= 'Z')
                               ? static_cast<char>(c - 'A' + 'a')
                               : c;
        if (lower != urn[i])
          return std::unexpected{Error::parse_error};
      }
      return parse(text.substr(9, 36));
    }
    if (text.size() == 36)
      return parse(text);
    if (text.size() == 38 && text.front() == '{' && text.back() == '}')
      return parse(text.substr(1, 36));
    if (text.size() == 32) {
      Uuid u;
      for (std::size_t i = 0; i < 16; ++i) {
        const int hi = detail::hex_value(text[2 * i]);
        const int lo = detail::hex_value(text[2 * i + 1]);
        if (hi < 0 || lo < 0)
          return std::unexpected{Error::parse_error};
        u.bytes[i] = static_cast<std::uint8_t>((hi << 4) | lo);
      }
      return u;
    }
    return std::unexpected{Error::parse_error};
  }

  /// RFC 9562 standard namespace UUIDs for Uuid::v5().
  static constexpr Uuid ns_dns() noexcept {
    return Uuid{{0x6b, 0xa7, 0xb8, 0x10, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4,
                 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8}};
  }
  static constexpr Uuid ns_url() noexcept {
    return Uuid{{0x6b, 0xa7, 0xb8, 0x11, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4,
                 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8}};
  }
  static constexpr Uuid ns_oid() noexcept {
    return Uuid{{0x6b, 0xa7, 0xb8, 0x12, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4,
                 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8}};
  }
  static constexpr Uuid ns_x500() noexcept {
    return Uuid{{0x6b, 0xa7, 0xb8, 0x14, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4,
                 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8}};
  }

  /// Constructs a UUID from 16 raw bytes.
  [[nodiscard]] static constexpr Uuid
  from_bytes(std::span<const std::byte, 16> raw) noexcept {
    Uuid u;
    for (std::size_t i = 0; i < 16; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(raw[i]);
    return u;
  }

  /// View of the 16 raw bytes in network byte order.
  [[nodiscard]] std::span<const std::byte, 16> as_bytes() const noexcept {
    return std::span<const std::byte, 16>{
        reinterpret_cast<const std::byte *>(bytes.data()), 16};
  }

  /// RFC 9562 version 8 (custom) UUID from 16 bytes, setting version 8 and RFC
  /// variant bits.
  [[nodiscard]] static constexpr Uuid
  v8(std::span<const std::byte, 16> raw) noexcept {
    Uuid u = from_bytes(raw);
    u.bytes[6] = static_cast<std::uint8_t>((u.bytes[6] & 0x0Fu) | 0x80u);
    u.bytes[8] = static_cast<std::uint8_t>((u.bytes[8] & 0x3Fu) | 0x80u);
    return u;
  }

  /// Deterministic RFC 9562 version 3 (MD5 name-based) UUID. Provided for
  /// compatibility with legacy systems; prefer v5() for new code.
  [[nodiscard]] static constexpr Uuid v3(const Uuid &ns,
                                         std::string_view name) noexcept {
    constexpr std::array<std::uint32_t, 64> s{
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
    constexpr std::array<std::uint32_t, 64> k{
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu,
        0x4787c62au, 0xa8304613u, 0xfd469501u, 0x698098d8u, 0x8b44f7afu,
        0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu,
        0x49b40821u, 0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau,
        0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u, 0x21e1cde6u,
        0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u,
        0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u,
        0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
        0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u,
        0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u, 0xf4292244u, 0x432aff97u,
        0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du,
        0x85845dd1u, 0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
        0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};
    std::uint32_t a0 = 0x67452301u, b0 = 0xefcdab89u, c0 = 0x98badcfeu,
                  d0 = 0x10325476u;
    const std::uint64_t total_len = 16u + static_cast<std::uint64_t>(name.size());
    const std::uint64_t total_bits = total_len * 8u;
    const auto byte_at = [&](std::uint64_t idx) constexpr noexcept -> std::uint8_t {
      if (idx < 16u)
        return ns.bytes[static_cast<std::size_t>(idx)];
      if (idx < total_len)
        return static_cast<std::uint8_t>(
            name[static_cast<std::size_t>(idx - 16u)]);
      if (idx == total_len)
        return 0x80u;
      return 0u;
    };
    const std::uint64_t padded_len = ((total_len + 9u + 63u) / 64u) * 64u;
    for (std::uint64_t off = 0; off < padded_len; off += 64u) {
      std::array<std::uint32_t, 16> m{};
      for (std::size_t i = 0; i < 16; ++i) {
        const std::uint64_t bi = off + static_cast<std::uint64_t>(i * 4);
        const auto get =
            [&](std::uint64_t pos) constexpr noexcept -> std::uint32_t {
          if (pos >= padded_len - 8u) {
            const auto shift =
                static_cast<unsigned>((pos - (padded_len - 8u)) * 8u);
            return static_cast<std::uint32_t>((total_bits >> shift) & 0xFFu);
          }
          return byte_at(pos);
        };
        m[i] = get(bi) | (get(bi + 1) << 8) | (get(bi + 2) << 16) |
               (get(bi + 3) << 24);
      }
      std::uint32_t a = a0, b = b0, c = c0, d = d0;
      for (std::size_t i = 0; i < 64; ++i) {
        std::uint32_t f = 0;
        std::size_t g = 0;
        if (i < 16) {
          f = (b & c) | ((~b) & d);
          g = i;
        } else if (i < 32) {
          f = (d & b) | ((~d) & c);
          g = (5 * i + 1) % 16;
        } else if (i < 48) {
          f = b ^ c ^ d;
          g = (3 * i + 5) % 16;
        } else {
          f = c ^ (b | (~d));
          g = (7 * i) % 16;
        }
        f += a + k[i] + m[g];
        a = d;
        d = c;
        c = b;
        b += std::rotl(f, static_cast<int>(s[i]));
      }
      a0 += a;
      b0 += b;
      c0 += c;
      d0 += d;
    }
    const std::array<std::uint32_t, 4> digest{a0, b0, c0, d0};
    Uuid u;
    for (std::size_t i = 0; i < 4; ++i) {
      u.bytes[i * 4 + 0] = static_cast<std::uint8_t>(digest[i] & 0xFFu);
      u.bytes[i * 4 + 1] = static_cast<std::uint8_t>((digest[i] >> 8) & 0xFFu);
      u.bytes[i * 4 + 2] = static_cast<std::uint8_t>((digest[i] >> 16) & 0xFFu);
      u.bytes[i * 4 + 3] = static_cast<std::uint8_t>((digest[i] >> 24) & 0xFFu);
    }
    u.bytes[6] = static_cast<std::uint8_t>((u.bytes[6] & 0x0Fu) | 0x30u);
    u.bytes[8] = static_cast<std::uint8_t>((u.bytes[8] & 0x3Fu) | 0x80u);
    return u;
  }

  /// Deterministic RFC 9562 version 5 (SHA-1 name-based) UUID.
  [[nodiscard]] static constexpr Uuid v5(const Uuid &ns,
                                         std::string_view name) noexcept {
    std::array<std::uint32_t, 5> h{0x67452301u, 0xEFCDAB89u, 0x98BADCFEu,
                                   0x10325476u, 0xC3D2E1F0u};
    const std::uint64_t total_len = 16u + static_cast<std::uint64_t>(name.size());
    const std::uint64_t total_bits = total_len * 8u;
    const auto byte_at = [&](std::uint64_t idx) constexpr noexcept -> std::uint8_t {
      if (idx < 16u)
        return ns.bytes[static_cast<std::size_t>(idx)];
      if (idx < total_len)
        return static_cast<std::uint8_t>(name[static_cast<std::size_t>(idx - 16u)]);
      if (idx == total_len)
        return 0x80u;
      return 0u;
    };
    const std::uint64_t padded_len = ((total_len + 9u + 63u) / 64u) * 64u;
    for (std::uint64_t off = 0; off < padded_len; off += 64u) {
      std::array<std::uint32_t, 80> w{};
      for (std::size_t i = 0; i < 16; ++i) {
        const std::uint64_t bi = off + static_cast<std::uint64_t>(i * 4);
        const auto get = [&](std::uint64_t pos) constexpr noexcept -> std::uint32_t {
          if (pos >= padded_len - 8u) {
            const auto shift =
                static_cast<unsigned>((padded_len - 1u - pos) * 8u);
            return static_cast<std::uint32_t>((total_bits >> shift) & 0xFFu);
          }
          return byte_at(pos);
        };
        w[i] = (get(bi) << 24) | (get(bi + 1) << 16) | (get(bi + 2) << 8) |
               get(bi + 3);
      }
      for (std::size_t i = 16; i < 80; ++i)
        w[i] = std::rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
      std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
      for (std::size_t i = 0; i < 80; ++i) {
        std::uint32_t f = 0, k = 0;
        if (i < 20) {
          f = (b & c) | ((~b) & d);
          k = 0x5A827999u;
        } else if (i < 40) {
          f = b ^ c ^ d;
          k = 0x6ED9EBA1u;
        } else if (i < 60) {
          f = (b & c) | (b & d) | (c & d);
          k = 0x8F1BBCDCu;
        } else {
          f = b ^ c ^ d;
          k = 0xCA62C1D6u;
        }
        const std::uint32_t temp = std::rotl(a, 5) + f + e + k + w[i];
        e = d;
        d = c;
        c = std::rotl(b, 30);
        b = a;
        a = temp;
      }
      h[0] += a;
      h[1] += b;
      h[2] += c;
      h[3] += d;
      h[4] += e;
    }
    Uuid u;
    for (std::size_t i = 0; i < 4; ++i) {
      const std::uint32_t word = h[i];
      u.bytes[i * 4 + 0] = static_cast<std::uint8_t>(word >> 24);
      u.bytes[i * 4 + 1] = static_cast<std::uint8_t>(word >> 16);
      u.bytes[i * 4 + 2] = static_cast<std::uint8_t>(word >> 8);
      u.bytes[i * 4 + 3] = static_cast<std::uint8_t>(word);
    }
    u.bytes[6] = static_cast<std::uint8_t>((u.bytes[6] & 0x0Fu) | 0x50u);
    u.bytes[8] = static_cast<std::uint8_t>((u.bytes[8] & 0x3Fu) | 0x80u);
    return u;
  }

  /// Creation time stored in a version 7 UUID; nullopt for other versions.
  [[nodiscard]] constexpr std::optional<
      std::chrono::sys_time<std::chrono::milliseconds>>
  timestamp() const noexcept {
    if (version() != 7 || (bytes[8] & 0xC0u) != 0x80u)
      return std::nullopt; // version 7, RFC variant
    std::int64_t ms = 0;
    for (std::size_t i = 0; i < 6; ++i)
      ms = (ms << 8) | bytes[i];
    return std::chrono::sys_time<std::chrono::milliseconds>{
        std::chrono::milliseconds{ms}};
  }

  auto operator<=>(const Uuid &) const = default;
};

/// Compile-time UUID literal; a typo is a compilation error.
///     using namespace rnd::literals;
///     constexpr auto id = "123e4567-e89b-12d3-a456-426614174000"_uuid;
inline namespace literals {
[[nodiscard]] consteval Uuid operator""_uuid(const char *text,
                                             std::size_t length) {
  const auto result = Uuid::parse(std::string_view{text, length});
  if (!result)
    throw "invalid UUID literal";
  return *result;
}
} // namespace literals

/// Builds version 7 UUIDs: 48-bit unix time in ms, a 42-bit monotonic counter
/// and 32 random bits. Values from one object are strictly increasing, even
/// within one millisecond or if the clock steps backwards (RFC 9562, method 1).
/// For that reason a time older than the previous one is NOT stored in the
/// result. To backdate historical records use rng.uuid_v7(time), which keeps no
/// state. The time is a parameter, so equal generator states and times give
/// equal results. Not thread-safe: use one object per thread.
class UuidV7Generator {
public:
  /// Any precision and any year: the time is never converted to nanoseconds.
  template <std::uniform_random_bit_generator G,
            class Duration = std::chrono::system_clock::duration>
  [[nodiscard]] Uuid operator()(G &g, std::chrono::sys_time<Duration> time =
                                          std::chrono::system_clock::now()) {
    // The top counter bit is kept clear on re-seeding, leaving 2^41 increments
    // of headroom.
    constexpr std::uint64_t counter_seed_mask = (counter_limit >> 1) - 1;

    const std::uint64_t now_ms = milliseconds_of(time);

    // The new state is built on the side and stored once every draw has
    // succeeded: a generator that throws (SecureEngine) leaves this one
    // unchanged.
    std::uint64_t next_ms = ms_, next_counter = counter_;
    if (!started_ || now_ms > next_ms) {
      next_ms = now_ms;
      next_counter = detail::draw_u64(g) & counter_seed_mask;
    } else if (++next_counter >= counter_limit) {
      // Counter exhausted inside one millisecond: borrow the next one.
      if (next_ms == max_ms)
        throw std::overflow_error{"rnd: UuidV7Generator timestamp overflow"};
      ++next_ms;
      next_counter = detail::draw_u64(g) & counter_seed_mask;
    }
    const std::uint64_t tail = detail::draw_u64(g);
    started_ = true;
    ms_ = next_ms;
    counter_ = next_counter;
    return layout(ms_, counter_, tail);
  }

  /// Call in the child of fork() on a copied generator: its next UUID starts a
  /// new millisecond with a fresh counter instead of repeating the parent's
  /// sequence.
  void after_fork() noexcept {
    if (started_)
      counter_ = counter_limit - 1; // the next increment borrows a millisecond
  }

  /// Last millisecond timestamp issued by this generator; nullopt before the
  /// first draw.
  [[nodiscard]] std::optional<std::chrono::sys_time<std::chrono::milliseconds>>
  last_timestamp() const noexcept {
    if (!started_)
      return std::nullopt;
    return std::chrono::sys_time<std::chrono::milliseconds>{
        std::chrono::milliseconds{static_cast<std::int64_t>(ms_)}};
  }

  /// One UUID with no state: all 42 counter bits are random, as nothing follows
  /// it.
  template <std::uniform_random_bit_generator G, class Duration>
  [[nodiscard]] static Uuid once(G &g, std::chrono::sys_time<Duration> time) {
    const std::uint64_t counter =
        detail::draw_u64(g) & ((std::uint64_t{1} << 42) - 1);
    const std::uint64_t tail = detail::draw_u64(g);
    return layout(milliseconds_of(time), counter, tail);
  }

private:
  static constexpr std::uint64_t counter_limit = std::uint64_t{1} << 42;
  static constexpr std::uint64_t max_ms = 0xFFFF'FFFF'FFFFull; // 48 bits

  // Times before 1970 or past the 48 bits are clamped.
  template <class Duration>
  [[nodiscard]] static std::uint64_t
  milliseconds_of(std::chrono::sys_time<Duration> time) noexcept {
    return detail::clamped_milliseconds(time);
  }

  [[nodiscard]] static Uuid layout(std::uint64_t ms, std::uint64_t c,
                                   std::uint64_t tail) {
    Uuid u;
    for (std::size_t i = 0; i < 6; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(ms >> (8 * (5 - i)));
    u.bytes[6] = static_cast<std::uint8_t>(
        0x70 | ((c >> 38) & 0x0F)); // version + counter[41:38]
    u.bytes[7] = static_cast<std::uint8_t>((c >> 30) & 0xFF); // counter[37:30]
    u.bytes[8] = static_cast<std::uint8_t>(
        0x80 | ((c >> 24) & 0x3F)); // variant + counter[29:24]
    u.bytes[9] = static_cast<std::uint8_t>((c >> 16) & 0xFF); // counter[23:16]
    u.bytes[10] = static_cast<std::uint8_t>((c >> 8) & 0xFF); // counter[15:8]
    u.bytes[11] = static_cast<std::uint8_t>(c & 0xFF);        // counter[7:0]
    for (std::size_t i = 0; i < 4; ++i)
      u.bytes[12 + i] =
          static_cast<std::uint8_t>(tail >> (8 * i)); // 32 random bits
    return u;
  }

  std::uint64_t ms_ = 0;
  std::uint64_t counter_ = 0;
  bool started_ = false;
};

} // namespace rnd

namespace rnd::detail {

// Shared parser/emitter for std::formatter<Uuid> and std::formatter<Ulid>.
struct IdFormatSpec {
  bool dynamic_width = false;
  char fill_char = ' ';
  char align = 0;
  std::size_t width = 0;
  std::size_t width_arg = 0;

  template <class ParseCtx>
  constexpr auto parse_alignment_and_width(ParseCtx &ctx,
                                           typename ParseCtx::iterator it,
                                           typename ParseCtx::iterator flags,
                                           const char *label) {
    dynamic_width = false;
    fill_char = ' ';
    align = 0;
    width = width_arg = 0;
    if (it != flags) {
      if ((flags - it) >= 2 &&
          (it[1] == '<' || it[1] == '>' || it[1] == '^')) {
        if (*it == '{')
          throw std::format_error{label};
        fill_char = *it++;
        align = *it++;
      } else if (*it == '<' || *it == '>' || *it == '^') {
        align = *it++;
      }
    }
    if (it != flags) {
      if (*it == '{') {
        ++it;
        if (it != flags && *it >= '0' && *it <= '9') {
          if (*it == '0' && (it + 1) != flags && it[1] >= '0' && it[1] <= '9')
            throw std::format_error{label};
          std::size_t id = 0;
          while (it != flags && *it >= '0' && *it <= '9') {
            const auto d = static_cast<std::size_t>(*it++ - '0');
            if (id > (std::numeric_limits<std::size_t>::max() - d) / 10)
              throw std::format_error{label};
            id = id * 10 + d;
          }
          ctx.check_arg_id(id);
          width_arg = id;
        } else {
          width_arg = ctx.next_arg_id();
        }
        if (it == flags || *it != '}')
          throw std::format_error{label};
        ++it;
        dynamic_width = true;
        if constexpr (requires { ctx.check_dynamic_spec_integral(width_arg); })
          ctx.check_dynamic_spec_integral(width_arg);
      } else {
        if (*it < '1' || *it > '9')
          throw std::format_error{label};
        std::size_t w = 0;
        while (it != flags && *it >= '0' && *it <= '9') {
          const auto digit = static_cast<std::size_t>(*it++ - '0');
          if (w > (std::numeric_limits<std::size_t>::max() - digit) / 10)
            throw std::format_error{label};
          w = w * 10 + digit;
        }
        width = w;
      }
    }
    if (it != flags)
      throw std::format_error{label};
    return it;
  }

  static constexpr auto find_end(std::format_parse_context &ctx,
                                 const char *label) {
    int depth = 0;
    auto end = ctx.begin();
    while (end != ctx.end()) {
      if (*end == '{')
        ++depth;
      else if (*end == '}') {
        if (depth == 0)
          break;
        --depth;
      }
      ++end;
    }
    if (depth != 0)
      throw std::format_error{label};
    return end;
  }

  template <class Context>
  auto emit(std::string_view core, Context &ctx, const char *label) const {
    std::size_t w = width;
    if (dynamic_width) {
      const auto arg = ctx.arg(width_arg);
      std::visit_format_arg(
          [&](auto &&val) {
            using T = std::decay_t<decltype(val)>;
            if constexpr (std::integral<T> && !std::same_as<T, bool> &&
                          !std::same_as<T, char>) {
              if constexpr (std::signed_integral<T>)
                if (val < 0)
                  throw std::format_error{label};
              if constexpr (sizeof(T) > sizeof(std::size_t))
                if (static_cast<std::uint64_t>(val) >
                    static_cast<std::uint64_t>(
                        std::numeric_limits<std::size_t>::max()))
                  throw std::format_error{label};
              w = static_cast<std::size_t>(val);
            } else {
              throw std::format_error{label};
            }
          },
          arg);
    }
    auto out = ctx.out();
    const std::size_t pad = w > core.size() ? w - core.size() : 0;
    const std::size_t left =
        align == '>' ? pad : (align == '^' ? pad / 2 : 0);
    const std::size_t right = pad - left;
    for (std::size_t i = 0; i < left; ++i)
      *out++ = fill_char;
    for (const char c : core)
      *out++ = c;
    for (std::size_t i = 0; i < right; ++i)
      *out++ = fill_char;
    return out;
  }
};

} // namespace rnd::detail

/// std::format("{}", uuid). Supports optional [fill][<|>|^][width][X][B|N|U],
/// including dynamic width ({:{}}).
/// Flags: X (uppercase), B (braces "{...}"), N (compact 32 hex), U (urn:uuid:...).
template <> struct std::formatter<rnd::Uuid> {
  rnd::detail::IdFormatSpec spec{};
  bool uppercase = false;
  bool braces = false;
  bool compact = false;
  bool urn = false;

  constexpr auto parse(std::format_parse_context &ctx) {
    uppercase = braces = compact = urn = false;
    auto it = ctx.begin();
    auto end = rnd::detail::IdFormatSpec::find_end(
        ctx, "unterminated UUID format specification");
    auto flags = end;
    while (flags != it && (flags[-1] == 'X' || flags[-1] == 'B' ||
                           flags[-1] == 'N' || flags[-1] == 'U')) {
      const char ch = *--flags;
      bool &flag = ch == 'X' ? uppercase
                   : ch == 'B' ? braces
                   : ch == 'N' ? compact
                               : urn;
      if (flag)
        throw std::format_error{"duplicate UUID format flag"};
      flag = true;
    }
    if ((static_cast<int>(braces) + static_cast<int>(compact) +
         static_cast<int>(urn)) > 1)
      throw std::format_error{"conflicting UUID format flags (B/N/U)"};
    static_cast<void>(spec.parse_alignment_and_width(
        ctx, it, flags, "invalid UUID format specification"));
    return end;
  }

  template <class Context> auto format(const rnd::Uuid &u, Context &ctx) const {
    if (compact) {
      std::array<char, 32> text{};
      const std::string_view digits =
          uppercase ? "0123456789ABCDEF" : "0123456789abcdef";
      for (std::size_t i = 0; i < 16; ++i) {
        text[2 * i] = digits[u.bytes[i] >> 4];
        text[2 * i + 1] = digits[u.bytes[i] & 0x0Fu];
      }
      return spec.emit(std::string_view{text.data(), text.size()}, ctx,
                       "invalid dynamic width for Uuid");
    }
    if (urn) {
      std::array<char, 45> text{};
      constexpr std::string_view prefix = "urn:uuid:";
      std::copy_n(prefix.begin(), prefix.size(), text.begin());
      u.write(std::span{text}.subspan<9, 36>(), uppercase);
      return spec.emit(std::string_view{text.data(), text.size()}, ctx,
                       "invalid dynamic width for Uuid");
    }
    std::array<char, 38> text{};
    text.front() = '{';
    text.back() = '}';
    u.write(std::span{text}.subspan<1, 36>(), uppercase);
    const std::string_view full{text.data(), text.size()};
    const std::string_view core = braces ? full : full.substr(1, 36);
    return spec.emit(core, ctx, "invalid dynamic width for Uuid");
  }
};

/// std::unordered_map<rnd::Uuid, T>
template <> struct std::hash<rnd::Uuid> {
  std::size_t operator()(const rnd::Uuid &u) const noexcept {
    const auto w = std::bit_cast<std::array<std::uint64_t, 2>>(u.bytes);
    const std::uint64_t h =
        rnd::stream_seed(w[0], w[1]); // every bit reaches every bit
    if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t))
      return static_cast<std::size_t>(h ^ (h >> 32));
    else
      return static_cast<std::size_t>(h);
  }
};

export namespace rnd {

// --------------------------------------------------------------------- ULID --

/// 128-bit Universally Unique Lexicographically Sortable Identifier (ULID):
/// 48-bit big-endian Unix ms timestamp followed by 80 bits of randomness.
struct Ulid {
  std::array<std::uint8_t, 16> bytes{};

  [[nodiscard]] static constexpr Ulid nil() noexcept { return {}; }
  [[nodiscard]] static constexpr Ulid max() noexcept {
    Ulid u;
    u.bytes.fill(0xFFu);
    return u;
  }
  [[nodiscard]] constexpr bool is_nil() const noexcept {
    return *this == nil();
  }
  [[nodiscard]] constexpr bool is_max() const noexcept {
    return *this == max();
  }

  [[nodiscard]] constexpr std::chrono::sys_time<std::chrono::milliseconds>
  timestamp() const noexcept {
    std::int64_t ms = 0;
    for (std::size_t i = 0; i < 6; ++i)
      ms = (ms << 8) | bytes[i];
    return std::chrono::sys_time<std::chrono::milliseconds>{
        std::chrono::milliseconds{ms}};
  }

  /// Writes 26 Crockford base32 characters without allocating.
  constexpr void write(std::span<char, 26> out) const noexcept {
    constexpr std::string_view digits = charset::crockford_base32;
    const auto put = [&](std::size_t first, std::size_t count,
                         std::uint64_t value) {
      for (std::size_t i = count; i-- > 0; value >>= 5)
        out[first + i] = digits[static_cast<std::size_t>(value & 31u)];
    };
    std::uint64_t ts = 0;
    for (std::size_t i = 0; i < 6; ++i)
      ts = (ts << 8) | bytes[i];
    std::uint64_t rhi = 0, rlo = 0;
    for (std::size_t i = 6; i < 11; ++i)
      rhi = (rhi << 8) | bytes[i];
    for (std::size_t i = 11; i < 16; ++i)
      rlo = (rlo << 8) | bytes[i];
    put(0, 10, ts);
    put(10, 8, rhi);
    put(18, 8, rlo);
  }

  [[nodiscard]] constexpr std::string to_string() const {
    std::array<char, 26> text{};
    write(text);
    return std::string(text.data(), text.size());
  }

  [[nodiscard]] static constexpr std::expected<Ulid, Error>
  parse(std::string_view text) noexcept {
    if (text.size() != 26)
      return std::unexpected{Error::parse_error};
    const auto decode = [](char c) constexpr noexcept -> int {
      if (c >= '0' && c <= '9')
        return c - '0';
      if (c >= 'a' && c <= 'z')
        c = static_cast<char>(c - 'a' + 'A');
      // Crockford Base32 decoding aliases.
      if (c == 'O')
        return 0;
      if (c == 'I' || c == 'L')
        return 1;
      constexpr std::string_view alphabet = charset::crockford_base32;
      for (std::size_t i = 10; i < alphabet.size(); ++i)
        if (alphabet[i] == c)
          return static_cast<int>(i);
      return -1;
    };
    std::array<std::uint8_t, 26> vals{};
    for (std::size_t i = 0; i < 26; ++i) {
      const int v = decode(text[i]);
      if (v < 0)
        return std::unexpected{Error::parse_error};
      vals[i] = static_cast<std::uint8_t>(v);
    }
    if (vals[0] > 7) // top 2 bits of 130-bit encoding must be 0
      return std::unexpected{Error::out_of_range};
    Ulid u;
    std::uint64_t ts = 0;
    for (std::size_t i = 0; i < 10; ++i)
      ts = (ts << 5) | vals[i];
    std::uint64_t rhi = 0, rlo = 0;
    for (std::size_t i = 10; i < 18; ++i)
      rhi = (rhi << 5) | vals[i];
    for (std::size_t i = 18; i < 26; ++i)
      rlo = (rlo << 5) | vals[i];
    for (std::size_t i = 6; i-- > 0; ts >>= 8)
      u.bytes[i] = static_cast<std::uint8_t>(ts & 0xFFu);
    for (std::size_t i = 11; i-- > 6; rhi >>= 8)
      u.bytes[i] = static_cast<std::uint8_t>(rhi & 0xFFu);
    for (std::size_t i = 16; i-- > 11; rlo >>= 8)
      u.bytes[i] = static_cast<std::uint8_t>(rlo & 0xFFu);
    return u;
  }

  /// Constructs a ULID from 16 raw bytes.
  [[nodiscard]] static constexpr Ulid
  from_bytes(std::span<const std::byte, 16> raw) noexcept {
    Ulid u;
    for (std::size_t i = 0; i < 16; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(raw[i]);
    return u;
  }

  /// View of the 16 raw bytes in big-endian lexicographic order.
  [[nodiscard]] std::span<const std::byte, 16> as_bytes() const noexcept {
    return std::span<const std::byte, 16>{
        reinterpret_cast<const std::byte *>(bytes.data()), 16};
  }

  auto operator<=>(const Ulid &) const = default;
};

inline namespace literals {
[[nodiscard]] consteval Ulid operator""_ulid(const char *text,
                                             std::size_t length) {
  const auto result = Ulid::parse(std::string_view{text, length});
  if (!result)
    throw "invalid ULID literal";
  return *result;
}
} // namespace literals

/// Monotonic ULID generator: within the same millisecond, increments the 80-bit
/// random field by 1 per the ULID specification. Throws std::overflow_error if
/// the 80-bit random field overflows inside a single millisecond.
class UlidGenerator {
public:
  template <std::uniform_random_bit_generator G,
            class Duration = std::chrono::system_clock::duration>
  [[nodiscard]] Ulid operator()(G &g, std::chrono::sys_time<Duration> time =
                                          std::chrono::system_clock::now()) {
    const std::uint64_t now_ms = detail::clamped_milliseconds(time);
    std::uint64_t next_ms = ms_;
    std::array<std::uint8_t, 10> next_rand = rand_;
    if (!started_ || force_reseed_ || now_ms > next_ms) {
      if (force_reseed_ && started_ && now_ms <= next_ms) {
        if (next_ms == 0xFFFF'FFFF'FFFFull)
          throw std::overflow_error{"rnd: UlidGenerator timestamp overflow"};
        ++next_ms;
      } else {
        next_ms = now_ms;
      }
      const std::uint64_t a = detail::draw_u64(g);
      const std::uint64_t b = detail::draw_u64(g);
      for (std::size_t i = 0; i < 8; ++i)
        next_rand[i] = static_cast<std::uint8_t>(a >> (8 * i));
      next_rand[8] = static_cast<std::uint8_t>(b);
      next_rand[9] = static_cast<std::uint8_t>(b >> 8);
    } else {
      bool carry = true;
      for (std::size_t i = 10; i-- > 0 && carry;) {
        if (next_rand[i] == 0xFFu) {
          next_rand[i] = 0;
        } else {
          ++next_rand[i];
          carry = false;
        }
      }
      if (carry)
        throw std::overflow_error{"rnd: UlidGenerator 80-bit random overflow"};
    }
    started_ = true;
    force_reseed_ = false;
    ms_ = next_ms;
    rand_ = next_rand;
    Ulid u;
    for (std::size_t i = 0; i < 6; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(ms_ >> (8 * (5 - i)));
    std::ranges::copy(rand_, u.bytes.begin() + 6);
    return u;
  }

  /// Call in the child of fork() so the next ULID advances the millisecond and
  /// draws a fresh 80-bit random field instead of repeating the parent's.
  void after_fork() noexcept {
    if (started_)
      force_reseed_ = true;
  }

  /// One stateless ULID with all 80 random bits drawn from `g`.
  template <std::uniform_random_bit_generator G,
            class Duration = std::chrono::system_clock::duration>
  [[nodiscard]] static Ulid once(G &g, std::chrono::sys_time<Duration> time =
                                           std::chrono::system_clock::now()) {
    UlidGenerator gen;
    return gen(g, time);
  }

  [[nodiscard]] std::optional<std::chrono::sys_time<std::chrono::milliseconds>>
  last_timestamp() const noexcept {
    if (!started_)
      return std::nullopt;
    return std::chrono::sys_time<std::chrono::milliseconds>{
        std::chrono::milliseconds{static_cast<std::int64_t>(ms_)}};
  }

private:
  std::uint64_t ms_ = 0;
  std::array<std::uint8_t, 10> rand_{};
  bool started_ = false;
  bool force_reseed_ = false;
};

} // namespace rnd

/// std::format("{}", ulid). Supports optional [fill][<|>|^][width][x],
/// including dynamic width ({:{}}). Flag x prints lowercase Crockford base32.
template <> struct std::formatter<rnd::Ulid> {
  rnd::detail::IdFormatSpec spec{};
  bool lowercase = false;

  constexpr auto parse(std::format_parse_context &ctx) {
    lowercase = false;
    auto it = ctx.begin();
    auto end = rnd::detail::IdFormatSpec::find_end(
        ctx, "unterminated ULID format specification");
    auto flags = end;
    if (flags != it && flags[-1] == 'x') {
      lowercase = true;
      --flags;
    }
    static_cast<void>(spec.parse_alignment_and_width(
        ctx, it, flags, "invalid ULID format specification"));
    return end;
  }

  template <class Context> auto format(const rnd::Ulid &u, Context &ctx) const {
    std::array<char, 26> text{};
    u.write(text);
    if (lowercase)
      for (char &c : text)
        if (c >= 'A' && c <= 'Z')
          c = static_cast<char>(c - 'A' + 'a');
    return spec.emit(std::string_view{text.data(), text.size()}, ctx,
                     "invalid dynamic width for Ulid");
  }
};

template <> struct std::hash<rnd::Ulid> {
  std::size_t operator()(const rnd::Ulid &u) const noexcept {
    const auto w = std::bit_cast<std::array<std::uint64_t, 2>>(u.bytes);
    const std::uint64_t h = rnd::stream_seed(w[0], w[1]);
    if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t))
      return static_cast<std::size_t>(h ^ (h >> 32));
    else
      return static_cast<std::size_t>(h);
  }
};


