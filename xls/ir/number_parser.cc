// Copyright 2020 The XLS Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "xls/ir/number_parser.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_replace.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/string_to_int.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/format_preference.h"

namespace xls {

// Parses the given input as an unsigned number (with no format prefix) of the
// given format. 'orig_string' is the string used in error message.
static absl::StatusOr<Bits> ParseUnsignedNumberHelper(
    std::string_view input, FormatPreference format,
    std::string_view orig_string, int64_t bit_count = kMinimumBitCount) {
  if (format == FormatPreference::kDefault) {
    return absl::InvalidArgumentError("Cannot specify default format.");
  }

  std::string numeric_string = absl::StrReplaceAll(input, {{"_", ""}});
  if (numeric_string.empty()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Could not convert %s to a number", orig_string));
  }

  if (format == FormatPreference::kUnsignedDecimal) {
    if (!absl::c_all_of(numeric_string, absl::ascii_isdigit)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Could not convert %s to 32-bit decimal number", orig_string));
    }
    // Consume the digits in chunks of up to 19 (the most that are guaranteed
    // to fit in a uint64_t: 10^19 - 1 < 2^64) using native parsing, and fold
    // each chunk into the running result with arbitrary-precision arithmetic:
    //   result = result * 10^len(chunk) + chunk.
    // The overwhelmingly common case (node ids, source locations, bit widths,
    // small literals) is a single chunk, which never touches `Bits`
    // arithmetic. Parsing one digit at a time with `Bits` arithmetic was ~100x
    // slower and dominated IR parsing time on large packages.
    constexpr int64_t kMaxChunkDigits = 19;
    // Powers of ten up to 10^19, indexed by exponent.
    static constexpr std::array<uint64_t, kMaxChunkDigits + 1> kPowersOfTen =
        [] {
          std::array<uint64_t, kMaxChunkDigits + 1> powers{};
          powers[0] = 1;
          for (int64_t i = 1; i <= kMaxChunkDigits; ++i) {
            powers[i] = powers[i - 1] * 10;
          }
          return powers;
        }();
    // Narrowed to the minimum width at every step; zero is zero-width.
    Bits result;
    std::string_view remaining = numeric_string;
    while (!remaining.empty()) {
      std::string_view chunk = remaining.substr(0, kMaxChunkDigits);
      remaining.remove_prefix(chunk.size());
      uint64_t chunk_value;
      // All-digit chunks of at most 19 characters always parse and fit.
      CHECK(absl::SimpleAtoi(chunk, &chunk_value));
      Bits chunk_bits =
          UBits(chunk_value, Bits::MinBitCountUnsigned(chunk_value));
      if (result.bit_count() == 0) {
        // result == 0, so result * 10^k + chunk == chunk.
        result = std::move(chunk_bits);
        continue;
      }
      Bits scaled =
          bits_ops::UMul(result, UBits(kPowersOfTen[chunk.size()], 64));
      result = bits_ops::DropLeadingZeroes(bits_ops::Add(
          scaled, bits_ops::ZeroExtend(chunk_bits, scaled.bit_count())));
    }
    return result;
  }

  int base;
  int base_bits;
  std::string base_name;
  if (format == FormatPreference::kBinary) {
    base = 2;
    base_bits = 1;
    base_name = "binary";
  } else if (format == FormatPreference::kHex) {
    base = 16;
    base_bits = 4;
    base_name = "hexadecimal";
  } else {
    return absl::InvalidArgumentError(
        absl::StrFormat("Invalid format: %d", format));
  }

  // Walk through string 64 bits at a time (16 hexadecimal symbols or 64
  // binary symbols) and convert each to a separate Bits value. Then
  // concatenate them all together.
  const int64_t step_size = 64 / base_bits;
  std::vector<Bits> chunks;
  for (int64_t i = 0; i < numeric_string.size(); i = i + step_size) {
    int64_t chunk_length =
        std::min<int64_t>(step_size, numeric_string.size() - i);
    absl::StatusOr<uint64_t> chunk_value =
        StrTo64Base(numeric_string.substr(i, chunk_length), base);
    if (!chunk_value.ok()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Could not convert %s to %s number: %s", orig_string,
                          base_name, chunk_value.status().message()));
    }
    chunks.push_back(UBits(*chunk_value, chunk_length * base_bits));
  }

  Bits unnarrowed = bits_ops::Concat(chunks);
  if (bit_count == kMinimumBitCount) {
    // Narrow the Bits value to be just wide enough to hold the value.
    int64_t new_width = unnarrowed.bit_count() - unnarrowed.CountLeadingZeros();
    return unnarrowed.Slice(0, new_width);
  }
  if (bit_count > unnarrowed.bit_count()) {
    BitsRope rope(bit_count);
    rope.push_back(unnarrowed);
    rope.push_back(Bits(bit_count - unnarrowed.bit_count()));
    return rope.Build();
  }
  return unnarrowed.Slice(0, bit_count);
}

absl::StatusOr<Bits> ParseUnsignedNumberWithoutPrefix(std::string_view input,
                                                      FormatPreference format,
                                                      int64_t bit_count) {
  return ParseUnsignedNumberHelper(input, format, /*orig_string=*/input,
                                   bit_count);
}

namespace {

struct ParsedSignAndFormat {
  Sign sign;
  FormatPreference format;
  std::string_view digits;
};

absl::StatusOr<ParsedSignAndFormat> ParseSignAndFormatPrefix(
    std::string_view input) {
  if (input.empty()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Cannot parse empty string as a number."));
  }
  Sign sign = Sign::kUnspecified;
  // The substring containing the actual numeric characters.
  std::string_view numeric_substring = input;
  if (input[0] == '-') {
    sign = Sign::kNegative;
    numeric_substring = numeric_substring.substr(1);
  } else if (input[0] == '+') {
    sign = Sign::kPositive;
    numeric_substring = numeric_substring.substr(1);
  }
  FormatPreference format = FormatPreference::kUnsignedDecimal;
  if (numeric_substring.size() >= 2 && numeric_substring[0] == '0') {
    char base_char = numeric_substring[1];
    if (base_char == 'b') {
      format = FormatPreference::kBinary;
    } else if (base_char == 'x') {
      format = FormatPreference::kHex;
    } else {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid numeric base %#x = '%c'. Expected 'b' or 'x'.", base_char,
          base_char));
    }
    numeric_substring = numeric_substring.substr(2);
  }
  if ((format == FormatPreference::kDefault ||
       format == FormatPreference::kUnsignedDecimal ||
       format == FormatPreference::kSignedDecimal) &&
      sign == Sign::kUnspecified) {
    // On a decimal number, unspecified sign implies it's positive.
    sign = Sign::kPositive;
  }
  return ParsedSignAndFormat{
      .sign = sign,
      .format = format,
      .digits = numeric_substring,
  };
}

struct ParsedUint64Magnitude {
  Sign sign;
  uint64_t magnitude;
  bool overflow;
};

// Parses the sign and unsigned magnitude of a numeric literal directly into a
// `uint64_t` (recording overflow instead of constructing an arbitrary-width
// `Bits` value). Validates syntax identically to `GetSignAndMagnitude`.
absl::StatusOr<ParsedUint64Magnitude> ParseSignAndUint64Magnitude(
    std::string_view input) {
  XLS_ASSIGN_OR_RETURN(ParsedSignAndFormat prefix,
                       ParseSignAndFormatPrefix(input));
  uint64_t base = 10;
  switch (prefix.format) {
    case FormatPreference::kUnsignedDecimal:
      base = 10;
      break;
    case FormatPreference::kBinary:
      base = 2;
      break;
    case FormatPreference::kHex:
      base = 16;
      break;
    default:
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid format: %d", prefix.format));
  }

  bool has_digits = false;
  uint64_t magnitude = 0;
  bool overflow = false;
  for (char c : prefix.digits) {
    if (c == '_') {
      continue;
    }
    has_digits = true;
    uint64_t digit = 0;
    if (prefix.format == FormatPreference::kUnsignedDecimal) {
      if (c >= '0' && c <= '9') {
        digit = static_cast<uint64_t>(c - '0');
      } else {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Could not convert %s to 32-bit decimal number", input));
      }
    } else if (prefix.format == FormatPreference::kBinary) {
      if (c == '0' || c == '1') {
        digit = static_cast<uint64_t>(c - '0');
      } else {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Could not convert %s to binary number: invalid digit '%c'", input,
            c));
      }
    } else {
      if (c >= '0' && c <= '9') {
        digit = static_cast<uint64_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        digit = static_cast<uint64_t>(10 + (c - 'a'));
      } else if (c >= 'A' && c <= 'F') {
        digit = static_cast<uint64_t>(10 + (c - 'A'));
      } else {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Could not convert %s to hexadecimal number: invalid digit '%c'",
            input, c));
      }
    }
    if (!overflow) {
      if (magnitude > (std::numeric_limits<uint64_t>::max() - digit) / base) {
        overflow = true;
      } else {
        magnitude = magnitude * base + digit;
      }
    }
  }
  if (!has_digits) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Could not convert %s to a number", input));
  }
  return ParsedUint64Magnitude{
      .sign = prefix.sign,
      .magnitude = magnitude,
      .overflow = overflow,
  };
}

}  // namespace

absl::StatusOr<std::pair<Sign, Bits>> GetSignAndMagnitude(
    std::string_view input) {
  // Literal numbers can be one of:
  //   1) decimal numbers, eg '123'
  //   2) binary numbers, eg '0b010101'
  //   3) hexadecimal numbers, eg '0xdeadbeef'
  // Binary and hexadecimal numbers can be arbitrarily large. Decimal numbers
  // must fit in 64 bits.
  XLS_ASSIGN_OR_RETURN(ParsedSignAndFormat prefix,
                       ParseSignAndFormatPrefix(input));
  XLS_ASSIGN_OR_RETURN(Bits value,
                       ParseUnsignedNumberHelper(prefix.digits, prefix.format,
                                                 /*orig_string=*/input));
  return std::make_pair(prefix.sign, value);
}

absl::StatusOr<Bits> ParseNumber(std::string_view input) {
  XLS_ASSIGN_OR_RETURN((auto [sign, magnitude]), GetSignAndMagnitude(input));
  bool is_negative = sign == Sign::kNegative;
  if (is_negative && !magnitude.IsZero()) {
    Bits result = bits_ops::Negate(
        bits_ops::ZeroExtend(magnitude, magnitude.bit_count() + 1));
    // We want to return the narrowest Bits object which can hold the (negative)
    // twos-complement number. Shave off all but one of the leading ones.
    int64_t leading_ones = 0;
    for (int64_t i = result.bit_count() - 1;
         i >= 0 && static_cast<int>(result.Get(i)) == 1; --i) {
      ++leading_ones;
    }
    XLS_RET_CHECK_GT(leading_ones, 0);
    return result.Slice(0, result.bit_count() - leading_ones + 1);
  }
  return magnitude;
}

absl::StatusOr<uint64_t> ParseNumberAsUint64(std::string_view input) {
  XLS_ASSIGN_OR_RETURN(ParsedUint64Magnitude parsed,
                       ParseSignAndUint64Magnitude(input));
  bool is_negative = parsed.sign == Sign::kNegative;
  if (parsed.overflow || (is_negative && parsed.magnitude != 0)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Value is not representable as an uint64_t: %s", input));
  }
  return parsed.magnitude;
}

absl::StatusOr<int64_t> ParseNumberAsInt64(std::string_view input) {
  XLS_ASSIGN_OR_RETURN(ParsedUint64Magnitude parsed,
                       ParseSignAndUint64Magnitude(input));
  bool is_negative = parsed.sign == Sign::kNegative;
  auto not_representable = [&]() {
    return absl::InvalidArgumentError(
        absl::StrFormat("Value is not representable as an int64_t: %s", input));
  };
  constexpr uint64_t kInt64Max =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  constexpr uint64_t kInt64MinMagnitude = uint64_t{1} << 63;
  if (!is_negative) {
    if (parsed.overflow || parsed.magnitude > kInt64Max) {
      return not_representable();
    }
    return static_cast<int64_t>(parsed.magnitude);
  }
  if (parsed.overflow || parsed.magnitude > kInt64MinMagnitude) {
    return not_representable();
  }
  if (parsed.magnitude == kInt64MinMagnitude) {
    return std::numeric_limits<int64_t>::min();
  }
  return -static_cast<int64_t>(parsed.magnitude);
}

absl::StatusOr<bool> ParseNumberAsBool(std::string_view input) {
  if (input == "true") {
    return true;
  }
  if (input == "false") {
    return false;
  }
  XLS_ASSIGN_OR_RETURN(ParsedUint64Magnitude parsed,
                       ParseSignAndUint64Magnitude(input));
  if (parsed.sign == Sign::kNegative || parsed.overflow ||
      parsed.magnitude > 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Value is not representable as a bool: %s", input));
  }
  return parsed.magnitude == 1;
}

}  // namespace xls
