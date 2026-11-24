// Copyright 2026 The XLS Authors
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

#![feature(explicit_state_access)]
#![feature(generics)]
#![feature(traits)]

////////////////////////////////////////////////////////////////////////////////
// Trait-configured counter
// A wrapping counter proc whose configuration is given by a single type
// parameter implementing the `CounterConfig` trait, rather than by a list of
// value parametrics. Each configuration only restates the constants that
// differ from the trait's defaults.
////////////////////////////////////////////////////////////////////////////////

trait CounterConfig {
    // Bit width of the counter value.
    const WIDTH: u32 = u32:8;
    // Value the counter starts from and wraps back to.
    const START: u32 = u32:0;
    // Amount added to the counter on every request.
    const STEP: u32 = u32:1;
    // Last value before wrapping; by default the largest value of `WIDTH`.
    const LIMIT: u32 = (u32:1 << Self::WIDTH) - u32:1;
}

// Uses all of the defaults.
struct ByteCounter {}

impl CounterConfig for ByteCounter {}

// A 4-bit counter going 2, 5, 8, 11, 2, ...; `LIMIT` follows from `WIDTH`.
struct NibbleCounter {}

impl CounterConfig for NibbleCounter {
    const WIDTH = u32:4;
    const START = u32:2;
    const STEP = u32:3;
}

// A decimal digit counter going 0, 1, ..., 9, 0, ...
struct DigitCounter {}

impl CounterConfig for DigitCounter {
    const WIDTH = u32:4;
    const LIMIT = u32:9;
}

fn advance<T: type>(count: uN[T::WIDTH]) -> uN[T::WIDTH] {
    if count as u32 > T::LIMIT - T::STEP {
        T::START as uN[T::WIDTH]
    } else {
        count + T::STEP as uN[T::WIDTH]
    }
}

#[test]
fn advance_test() {
    assert_eq(advance<ByteCounter>(u8:0), u8:1);
    assert_eq(advance<ByteCounter>(u8:255), u8:0);
    assert_eq(advance<NibbleCounter>(u4:11), u4:14);
    assert_eq(advance<NibbleCounter>(u4:14), u4:2);
    assert_eq(advance<DigitCounter>(u4:8), u4:9);
    assert_eq(advance<DigitCounter>(u4:9), u4:0);
}

// Sends the current count on every request.
proc Counter<T: type> {
    req_r: chan<()> in,
    value_s: chan<uN[T::WIDTH]> out,
    count: uN[T::WIDTH],
}

impl Counter<T> {
    fn new(req_r: chan<()> in, value_s: chan<uN[T::WIDTH]> out) -> Self {
        Self { req_r, value_s, count: T::START as uN[T::WIDTH] }
    }

    fn next(self) {
        let count = read(self.count);
        let (tok, _) = recv(join(), self.req_r);
        send(tok, self.value_s, count);
        write(self.count, advance<T>(count));
    }
}

proc Main {}

impl Main {
    fn new
        (req_r: chan<()>[3] in, byte_s: chan<u8> out, nibble_s: chan<u4> out, digit_s: chan<u4> out)
        -> Self {
        Counter<ByteCounter>::new(req_r[0], byte_s).spawn();
        Counter<NibbleCounter>::new(req_r[1], nibble_s).spawn();
        Counter<DigitCounter>::new(req_r[2], digit_s).spawn();
        Self {}
    }
}

#[test]
proc TestMain {
    req_s: chan<()>[3] out,
    byte_r: chan<u8> in,
    nibble_r: chan<u4> in,
    digit_r: chan<u4> in,
    terminator: chan<bool> out,
}

impl TestMain {
    fn new(terminator: chan<bool> out) -> Self {
        let (req_s, req_r) = chan<()>[3]("req");
        let (byte_s, byte_r) = chan<u8>("byte");
        let (nibble_s, nibble_r) = chan<u4>("nibble");
        let (digit_s, digit_r) = chan<u4>("digit");
        Main::new(req_r, byte_s, nibble_s, digit_s).spawn();
        Self { req_s, byte_r, nibble_r, digit_r, terminator }
    }

    fn next(self) {
        let tok = for (expected, tok): (u8, token) in u8:0..u8:3 {
            let tok = send(tok, self.req_s[0], ());
            let (tok, value) = recv(tok, self.byte_r);
            assert_eq(value, expected);
            tok
        }(join());

        let tok = for (expected, tok): (u4, token) in [u4:2, u4:5, u4:8, u4:11, u4:14, u4:2] {
            let tok = send(tok, self.req_s[1], ());
            let (tok, value) = recv(tok, self.nibble_r);
            assert_eq(value, expected);
            tok
        }(tok);

        let tok = for (i, tok): (u32, token) in u32:0..u32:12 {
            let tok = send(tok, self.req_s[2], ());
            let (tok, value) = recv(tok, self.digit_r);
            assert_eq(value, (i % u32:10) as u4);
            tok
        }(tok);

        send(tok, self.terminator, true);
    }
}
