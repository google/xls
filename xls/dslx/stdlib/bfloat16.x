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

// bfloat16 routines.
import apfloat;
import std;

pub type BF16 = apfloat::APFloat<u32:8, u32:7>;
pub type FloatTag = apfloat::APFloatTag;
pub type TaggedBF16 = (FloatTag, BF16);

pub fn qnan() -> BF16 { apfloat::qnan<BF16::EXP_SIZE, BF16::FRACTION_SIZE>() }

pub fn is_nan(f: BF16) -> bool { apfloat::is_nan<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f) }

pub fn inf(sign: u1) -> BF16 { apfloat::inf<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(sign) }

pub fn is_inf(f: BF16) -> bool { apfloat::is_inf<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f) }

pub fn is_pos_inf(f: BF16) -> bool { apfloat::is_pos_inf<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f) }

pub fn is_neg_inf(f: BF16) -> bool { apfloat::is_neg_inf<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f) }

pub fn zero(sign: u1) -> BF16 { apfloat::zero<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(sign) }

pub fn one(sign: u1) -> BF16 { apfloat::one<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(sign) }

pub fn max_normal(sign: u1) -> BF16 {
    apfloat::max_normal<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(sign)
}

pub fn negate(x: BF16) -> BF16 { apfloat::negate(x) }

pub fn max_normal_exp() -> sN[BF16::EXP_SIZE] { apfloat::max_normal_exp<BF16::EXP_SIZE>() }

pub fn min_normal_exp() -> sN[BF16::EXP_SIZE] { apfloat::min_normal_exp<BF16::EXP_SIZE>() }

pub fn unbiased_exponent(f: BF16) -> sN[BF16::EXP_SIZE] {
    apfloat::unbiased_exponent<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f)
}

pub fn bias(unbiased_exponent_in: sN[BF16::EXP_SIZE]) -> uN[BF16::EXP_SIZE] {
    apfloat::bias(unbiased_exponent_in)
}

pub fn flatten(f: BF16) -> uN[BF16::TOTAL_SIZE] {
    apfloat::flatten<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f)
}

pub fn unflatten(f: uN[BF16::TOTAL_SIZE]) -> BF16 {
    apfloat::unflatten<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f)
}

pub fn ldexp(f: BF16, e: s32) -> BF16 { apfloat::ldexp(f, e) }

pub fn cast_from_fixed_using_rne<NUM_SRC_BITS: u32>(s: sN[NUM_SRC_BITS]) -> BF16 {
    apfloat::cast_from_fixed_using_rne<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(s)
}

pub fn cast_from_fixed_using_rz<NUM_SRC_BITS: u32>(s: sN[NUM_SRC_BITS]) -> BF16 {
    apfloat::cast_from_fixed_using_rz<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(s)
}

pub fn cast_to_fixed<NUM_DST_BITS: u32>(to_cast: BF16) -> sN[NUM_DST_BITS] {
    apfloat::cast_to_fixed<NUM_DST_BITS, BF16::EXP_SIZE, BF16::FRACTION_SIZE>(to_cast)
}

pub fn subnormals_to_zero(f: BF16) -> BF16 {
    apfloat::subnormals_to_zero<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f)
}

pub fn is_zero_or_subnormal(f: BF16) -> bool {
    apfloat::is_zero_or_subnormal<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(f)
}

pub fn eq_2(x: BF16, y: BF16) -> bool { apfloat::eq_2<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(x, y) }

pub fn gt_2(x: BF16, y: BF16) -> bool { apfloat::gt_2<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(x, y) }

pub fn gte_2(x: BF16, y: BF16) -> bool { apfloat::gte_2<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(x, y) }

pub fn lt_2(x: BF16, y: BF16) -> bool { apfloat::lt_2<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(x, y) }

pub fn lte_2(x: BF16, y: BF16) -> bool { apfloat::lte_2<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(x, y) }

pub fn minimum(x: BF16, y: BF16) -> BF16 { apfloat::minimum(x, y) }

pub fn maximum(x: BF16, y: BF16) -> BF16 { apfloat::maximum(x, y) }

pub fn minimum_number(x: BF16, y: BF16) -> BF16 { apfloat::minimum_number(x, y) }

pub fn maximum_number(x: BF16, y: BF16) -> BF16 { apfloat::maximum_number(x, y) }

pub fn normalize(sign: u1, exp: u8, fraction_with_hidden: u8) -> BF16 {
    apfloat::normalize<BF16::EXP_SIZE, BF16::FRACTION_SIZE>(sign, exp, fraction_with_hidden)
}

pub fn to_int<RESULT_SZ: u32>(x: BF16) -> sN[RESULT_SZ] {
    apfloat::to_int<BF16::EXP_SIZE, BF16::FRACTION_SIZE, RESULT_SZ>(x)
}

pub fn to_int16(x: BF16) -> s16 { apfloat::to_int<BF16::EXP_SIZE, BF16::FRACTION_SIZE, u32:16>(x) }

pub fn to_uint<RESULT_SZ: u32>(x: BF16) -> uN[RESULT_SZ] { apfloat::to_uint<RESULT_SZ>(x) }

pub fn to_uint16(x: BF16) -> u16 { apfloat::to_uint<u32:16>(x) }

// Converts `x` to a signed integer, rounding to nearest with ties to even.
pub fn to_int_rne<RESULT_SZ: u32>(x: BF16) -> sN[RESULT_SZ] { apfloat::to_int_rne<RESULT_SZ>(x) }

// Converts `x` to an unsigned integer, rounding to nearest with ties to even.
pub fn to_uint_rne<RESULT_SZ: u32>(x: BF16) -> uN[RESULT_SZ] { apfloat::to_uint_rne<RESULT_SZ>(x) }

pub fn to_int_or_uint_rne
    <MAX_RESULT_SZ: u32, RESULT_SZ_BITS: u32 = {std::clog2(MAX_RESULT_SZ + u32:1)}>
    (x: BF16, result_signed: bool, result_sz: uN[RESULT_SZ_BITS]) -> uN[MAX_RESULT_SZ] {
    apfloat::to_int_or_uint_rne<MAX_RESULT_SZ>(x, result_signed, result_sz)
}

pub fn tag(f: BF16) -> FloatTag { apfloat::tag(f) }

// Increments the fraction of the input BF16 by one and returns the
// normalized result. Input must be a normal *non-zero* number.
pub fn increment_fraction(x: BF16) -> BF16 {
    // Add the hidden bit and one (the increment amount) to the fractional part.
    // If it overflows 8 bits the number must be normalized.
    let new_fraction = u9:0x80 + (x.fraction as u9) + u9:1;
    let new_fraction_msb = new_fraction[8+:u1];
    match (new_fraction_msb, x.bexp >= u8:0xfe) {
        // Overflow to infinity.
        (true, true) => inf(x.sign),
        // Significand overflowed, normalize.
        (true, false) => BF16 { sign: x.sign, bexp: x.bexp + u8:1, fraction: new_fraction[1+:u7] },
        // No normalization required.
        (_, _) => BF16 { sign: x.sign, bexp: x.bexp, fraction: new_fraction[:7] },
    }
}

#[test]
fn increment_fraction_bf16_test() {
    // No normalization required.
    assert_eq(
        increment_fraction(BF16 { sign: u1:0, bexp: u8:42, fraction: u7:0 }),
        BF16 { sign: u1:0, bexp: u8:42, fraction: u7:1 });
    assert_eq(
        increment_fraction(BF16 { sign: u1:1, bexp: u8:42, fraction: u7:0 }),
        BF16 { sign: u1:1, bexp: u8:42, fraction: u7:1 });
    assert_eq(
        increment_fraction(BF16 { sign: u1:0, bexp: u8:42, fraction: u7:12 }),
        BF16 { sign: u1:0, bexp: u8:42, fraction: u7:13 });
    assert_eq(
        increment_fraction(BF16 { sign: u1:0, bexp: u8:254, fraction: u7:0x3f }),
        BF16 { sign: u1:0, bexp: u8:254, fraction: u7:0x40 });

    // Normalization required.
    assert_eq(
        increment_fraction(BF16 { sign: u1:1, bexp: u8:1, fraction: u7:0x7f }),
        BF16 { sign: u1:1, bexp: u8:2, fraction: u7:0 });
    assert_eq(
        increment_fraction(BF16 { sign: u1:0, bexp: u8:123, fraction: u7:0x7f }),
        BF16 { sign: u1:0, bexp: u8:124, fraction: u7:0 });

    // Overflow to infinity.
    assert_eq(increment_fraction(BF16 { sign: u1:0, bexp: u8:254, fraction: u7:0x7f }), inf(u1:0));
    assert_eq(increment_fraction(BF16 { sign: u1:1, bexp: u8:254, fraction: u7:0x7f }), inf(u1:1));
}

pub fn add<USE_LZA: bool = {false}>(x: BF16, y: BF16) -> BF16 {
    apfloat::add<BF16::EXP_SIZE, BF16::FRACTION_SIZE, USE_LZA>(x, y)
}

pub fn sub<USE_LZA: bool = {false}>(x: BF16, y: BF16) -> BF16 {
    apfloat::sub<BF16::EXP_SIZE, BF16::FRACTION_SIZE, USE_LZA>(x, y)
}

pub fn mul(x: BF16, y: BF16) -> BF16 { apfloat::mul(x, y) }

pub fn full_precision_mul(x: BF16, y: BF16) -> apfloat::APFloat<u32:8, u32:15> {
    apfloat::full_precision_mul(x, y)
}

pub fn fma(a: BF16, b: BF16, c: BF16) -> BF16 { apfloat::fma(a, b, c) }

pub fn has_fractional_part(f: BF16) -> bool { apfloat::has_fractional_part(f) }

pub fn has_negative_exponent(f: BF16) -> bool { apfloat::has_negative_exponent(f) }

pub fn ceil_with_denorms(f: BF16) -> BF16 { apfloat::ceil_with_denorms(f) }

pub fn ceil_daz(f: BF16) -> BF16 { apfloat::ceil_daz(f) }

pub fn floor_with_denorms(f: BF16) -> BF16 { apfloat::floor_with_denorms(f) }

pub fn floor_daz(f: BF16) -> BF16 { apfloat::floor_daz(f) }

pub fn trunc(f: BF16) -> BF16 { apfloat::trunc(f) }

pub fn round<ROUND_STYLE: apfloat::RoundStyle = {apfloat::RoundStyle::TIES_TO_EVEN}>
    (f: BF16) -> BF16 {
    apfloat::round<BF16::EXP_SIZE, BF16::FRACTION_SIZE, ROUND_STYLE>(f)
}

#[test]
fn round_test() {
    let minus_tiny_bf16 = BF16 {
        sign: u1:1,
        bexp: bias(min_normal_exp()),
        fraction: std::unsigned_max_value<BF16::FRACTION_SIZE>(),
    };
    assert_eq(zero(u1:1), round<apfloat::RoundStyle::TIES_TO_EVEN>(minus_tiny_bf16));

    // 1.5
    let one_dot_five = BF16 {
        sign: u1:0,
        bexp: bias(sN[BF16::EXP_SIZE]:0),
        fraction: uN[BF16::FRACTION_SIZE]:1 << (BF16::FRACTION_SIZE - u32:1),
    };
    // 2.0
    let expected =
        BF16 { sign: u1:0, bexp: bias(sN[BF16::EXP_SIZE]:1), fraction: uN[BF16::FRACTION_SIZE]:0 };
    assert_eq(expected, round<apfloat::RoundStyle::TIES_TO_EVEN>(one_dot_five));

    // -1.5
    let minus_one_dot_five = BF16 {
        sign: u1:1,
        bexp: bias(sN[BF16::EXP_SIZE]:0),
        fraction: uN[BF16::FRACTION_SIZE]:1 << (BF16::FRACTION_SIZE - u32:1),
    };
    // -2.0
    let expected =
        BF16 { sign: u1:1, bexp: bias(sN[BF16::EXP_SIZE]:1), fraction: uN[BF16::FRACTION_SIZE]:0 };
    assert_eq(expected, round<apfloat::RoundStyle::TIES_TO_EVEN>(minus_one_dot_five));
}

#[quickcheck(exhaustive)]
fn to_int_rne_matches_reference(x: u16) -> bool {
    let f = unflatten(x);
    to_int_rne<u32:8>(f) == to_int<u32:8>(round(f)) &&
    to_uint_rne<u32:8>(f) == to_uint<u32:8>(round(f)) &&
    to_int_rne<u32:4>(f) == to_int<u32:4>(round(f)) &&
    to_uint_rne<u32:4>(f) == to_uint<u32:4>(round(f))
}

#[quickcheck(exhaustive)]
fn to_int_or_uint_rne_matches_static(x: u16) -> bool {
    let f = unflatten(x);
    to_int_or_uint_rne<u32:8>(f, true, u4:8) == to_int_rne<u32:8>(f) as u8 &&
    to_int_or_uint_rne<u32:8>(f, false, u4:8) == to_uint_rne<u32:8>(f) &&
    to_int_or_uint_rne<u32:8>(f, true, u4:4) == to_int_rne<u32:4>(f) as s8 as u8 &&
    to_int_or_uint_rne<u32:8>(f, false, u4:4) == to_uint_rne<u32:4>(f) as u8 &&
    to_int_or_uint_rne<u32:4>(f, true, u3:4) == to_int_rne<u32:4>(f) as u4 &&
    to_int_or_uint_rne<u32:4>(f, false, u3:4) == to_uint_rne<u32:4>(f)
}

pub fn from_float32(f32: apfloat::APFloat<u32:8, u32:23>) -> BF16 {
    apfloat::downcast_rne<BF16::FRACTION_SIZE, BF16::EXP_SIZE>(f32)
}

// Converts the given signed integer to bfloat16. For s8, all values can be
// captured exactly, so no need to round or handle overflow.
pub fn from_int8(x: s8) -> BF16 {
    const MAX_EXPONENT = u4:6;
    const BIAS = u8:127;

    let sign = std::msb(x as u8);
    let unsigned = if sign { -x as u7 } else { x as u7 };

    // Remove leading 1.
    let lz = clz(unsigned) as u4;
    let fraction = unsigned << (lz + u4:1);

    let exp = MAX_EXPONENT - lz;
    let bexp = exp as u8 + BIAS;

    let result = BF16 { sign, bexp, fraction };

    // Handle special cases: zero and max negative s8.
    let result = if unsigned == u7:0 { zero(sign) } else { result };
    let max_neg_s8 = BF16 { sign: u1:1, bexp: u8:134, fraction: u7:0 };
    let result = if x == s8:-128 { max_neg_s8 } else { result };
    result
}

#[test]
fn from_int8_test() {
    let expected = BF16 { sign: u1:0, bexp: u8:130, fraction: u7:64 };
    let actual = from_int8(s8:12);
    assert_eq(expected, actual);

    let expected = one(u1:1);
    let actual = from_int8(s8:-1);
    assert_eq(expected, actual);

    let val = s8:35;
    let actual = to_int16(from_int8(val));
    assert_eq(val as s16, actual);

    let val = s8:-35;
    let actual = to_int16(from_int8(val));
    assert_eq(val as s16, actual);

    let val = s8:127;
    let actual = to_int16(from_int8(val));
    assert_eq(val as s16, actual);

    let val = s8:-150;
    let actual = to_int16(from_int8(val));
    assert_eq(val as s16, actual);

    let val = s8:-42;
    let actual = to_int16(from_int8(val));
    assert_eq(val as s16, actual);

    let val = s8:0;
    let actual = to_int16(from_int8(val));
    assert_eq(val as s16, actual);

    let val = s8:-128;
    let actual = to_int16(from_int8(val));
    assert_eq(val as s16, actual);
}

// NB s5 to ensure no rounding during the add occurs.
#[quickcheck(exhaustive)]
fn add_less_than_one_half_round_check(f_i: s5) -> bool {
    let f = f_i as s8;
    let flt = from_int8(f);
    let is_neg = f < s8:0;
    let less_than_one_half = BF16 { sign: is_neg, bexp: bias(s8:-2), fraction: u7:0b011_0000 };
    round<apfloat::RoundStyle::TIES_TO_EVEN>(add(flt, less_than_one_half)) == flt &&
    round<apfloat::RoundStyle::TIES_TO_AWAY>(add(flt, less_than_one_half)) == flt
}

// NB s5 to ensure no rounding during the add occurs.
#[quickcheck(exhaustive)]
fn add_more_than_one_half_round_check(f_i: s5) -> bool {
    let f = f_i as s8;
    let flt = from_int8(f);
    let is_neg = f < s8:0;
    let flt_plus_one = from_int8(f + if is_neg { s8:-1 } else { s8:1 });
    let more_than_one_half = BF16 { sign: is_neg, bexp: bias(s8:-1), fraction: u7:0b111_0000 };
    round<apfloat::RoundStyle::TIES_TO_EVEN>(add(flt, more_than_one_half)) == flt_plus_one &&
    round<apfloat::RoundStyle::TIES_TO_AWAY>(add(flt, more_than_one_half)) == flt_plus_one
}

// NB s5 to ensure no rounding during the add occurs.
#[quickcheck(exhaustive)]
fn add_one_half_round_to_even_check(f_i: s5) -> bool {
    let f = f_i as s8;
    let flt = from_int8(f);
    let is_neg = f < s8:0;

    let flt_plus_one = from_int8(f + if is_neg { s8:-1 } else { s8:1 });

    let f_is_even = !(f as u8)[0+:u1];
    let one_half = BF16 { sign: is_neg, bexp: bias(s8:-1), fraction: u7:0 };
    if f_is_even {
        round<apfloat::RoundStyle::TIES_TO_EVEN>(add(flt, one_half)) == flt
    } else {
        round<apfloat::RoundStyle::TIES_TO_EVEN>(add(flt, one_half)) == flt_plus_one
    }
}

// NB s5 to ensure no rounding during the add occurs.
#[quickcheck(exhaustive)]
fn add_one_half_round_to_away_check(f_i: s5) -> bool {
    let f = f_i as s8;
    let flt = from_int8(f);
    let is_neg = f < s8:0;
    let flt_plus_one = from_int8(f + if is_neg { s8:-1 } else { s8:1 });
    let one_half = BF16 { sign: is_neg, bexp: bias(s8:-1), fraction: u7:0 };
    round<apfloat::RoundStyle::TIES_TO_AWAY>(add(flt, one_half)) == flt_plus_one
}

#[quickcheck]
fn int_roundtrip(x: s8) -> bool { to_int16(from_int8(x)) == x as s16 }

#[quickcheck]
fn uint_roundtrip(x: u7) -> bool { to_uint<u32:7>(from_int8(x as s8)) == x }

#[quickcheck]
fn uint_roundtrip_as_u16(x: u7) -> bool { to_uint16(from_int8(x as s8)) == x as u16 }

#[quickcheck]
fn float32_to_bfloat16_no_precision_loss
    (sign: u1, bexp: uN[BF16::EXP_SIZE], fraction: uN[BF16::FRACTION_SIZE]) -> bool {
    const F32_EXP_SZ = u32:8;
    const F32_FRACTION_SZ = u32:23;
    let bexp_f32 = bexp;
    let fraction_f32 = fraction ++ uN[F32_FRACTION_SZ - BF16::FRACTION_SIZE]:0;
    type F32 = apfloat::APFloat<F32_EXP_SZ, F32_FRACTION_SZ>;
    const BF16_EXP_MAX = std::unsigned_max_value<BF16::EXP_SIZE>();
    (bexp == uN[BF16::EXP_SIZE]:0) || (bexp == BF16_EXP_MAX) ||
    (from_float32(F32 { sign, bexp: bexp_f32, fraction: fraction_f32 }) ==
    BF16 { sign, bexp, fraction })
}

#[quickcheck]
fn float32_to_bfloat16_subnormals_flushed_to_zero(sign: u1, fraction: u23) -> bool {
    const F32_EXP_SZ = u32:8;
    const F32_FRACTION_SZ = u32:23;
    type F32 = apfloat::APFloat<F32_EXP_SZ, F32_FRACTION_SZ>;
    from_float32(F32 { sign, bexp: uN[F32_EXP_SZ]:0, fraction }) == zero(sign)
}

// Converts the given unsigned integer to bfloat16. For u8, all values can be
// captured exactly, so no need to round or handle overflow.
pub fn from_uint8(x: u8) -> BF16 {
    const MAX_EXPONENT = u4:7;
    const BIAS = std::signed_max_value<BF16::EXP_SIZE>() as u8;  // 127

    // Remove leading 1.
    let lz = clz(x) as u4;
    // Shifted by at last 1 so lowest bit is 0
    let fraction = (x << (lz + u4:1))[1+:u7];

    let exp = MAX_EXPONENT - lz;
    let bexp = exp as u8 + BIAS;

    let sign = u1:0;
    let result = BF16 { sign, bexp, fraction };

    // Handle special cases: zero and max negative s8.
    if x == u8:0 { zero(sign) } else { result }
}

#[test]
fn from_uint8_test() {
    let expected = BF16 { sign: u1:0, bexp: u8:130, fraction: u7:64 };
    let actual = from_uint8(u8:12);
    assert_eq(expected, actual);

    let expected = one(u1:0);
    let actual = from_uint8(u8:1);
    assert_eq(expected, actual);

    let val = u8:35;
    let actual = to_uint16(from_uint8(val));
    assert_eq(val as u16, actual);

    let val = u8:127;
    let actual = to_uint16(from_uint8(val));
    assert_eq(val as u16, actual);

    let val = u8:255;
    let actual = to_uint16(from_uint8(val));
    assert_eq(val as u16, actual);

    let val = u8:0;
    let actual = to_uint16(from_uint8(val));
    assert_eq(val as u16, actual);
}

#[quickcheck]
fn uint8_roundtrip(x: u8) -> bool { to_uint16(from_uint8(x)) == x as u16 }
