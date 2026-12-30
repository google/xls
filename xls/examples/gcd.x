// Copyright 2023 The XLS Authors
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

import std;

// https://en.wikipedia.org/wiki/Greatest_common_divisor#Euclidean_algorithm
fn gcd_euclidean<N: u32, DN: u32 = {N * 2}>(a: uN[N], b: uN[N]) -> uN[N] {
    let (gcd, _) = for (_, (a, b)) in 0..DN {
        if b == 0 { (a, b) } else { (b, (std::iterative_div_mod(a, b)).1) }
    }((a, b));
    gcd
}

fn gcd_binary_match<N: u32>(a: uN[N], b: uN[N], d: uN[N]) -> (uN[N], uN[N], uN[N]) {
    match (a[0:1], b[0:1]) {
        (0, 1) => (b, a >> 1, d),
        (1, 0) => (a, b >> 1, d),
        (0, 0) => (a >> 1, b >> 1, d + 1),
        (1, 1) => ((a - b) >> 1, b, d),
    }
}

// https://en.wikipedia.org/wiki/Greatest_common_divisor#Binary_GCD_algorithm
fn gcd_binary<N: u32, DN: u32 = {N * 2}>(a: uN[N], b: uN[N]) -> uN[N] {
    let (a, _, d) = for (_, (a, b, d)) in 0..DN {
        if a == b {
            (a, b, d)
        } else if a < b {
            gcd_binary_match(b, a, d)
        } else {
            gcd_binary_match(a, b, d)
        }
    }((a, b, uN[N]:0));
    (a << d)
}

// A proc that computes the Euclidean GCD one step per tick: each tick performs
// a single modulo, so the result takes a data-dependent number of ticks, in
// contrast to the fixed-latency `gcd_euclidean` function above. A new request
// is accepted only while the proc is idle.
proc gcd_euclidean_proc<N: u32> {
    request_r: chan<(uN[N], uN[N])> in,
    result_s: chan<uN[N]> out,
    // The current (a, b) pair, and whether a computation is in progress.
    state: (uN[N], uN[N], bool),
}

impl gcd_euclidean_proc<N> {
    fn new(request_r: chan<(uN[N], uN[N])> in, result_s: chan<uN[N]> out) -> Self {
        Self { request_r, result_s, state: (uN[N]:0, uN[N]:0, false) }
    }

    fn next(self) {
        let (a, b, busy) = read(self.state);
        let (tok, request) = recv_if(join(), self.request_r, !busy, (uN[N]:0, uN[N]:0));
        let (a, b) = if busy { (a, b) } else { request };

        // gcd(a, 0) == a; otherwise take one Euclidean step: (a, b) -> (b, a % b).
        let done = b == uN[N]:0;
        send_if(tok, self.result_s, done, a);
        write(self.state, if done { (uN[N]:0, uN[N]:0, false) } else { (b, a % b, true) });
    }
}

#[test]
fn gcd_euclidean_test() {
    assert_eq(u8:6, gcd_euclidean(u8:48, u8:18));
    assert_eq(u8:6, gcd_euclidean(u8:18, u8:48));
}

#[test]
fn gcd_binary_test() {
    assert_eq(u8:6, gcd_binary(u8:48, u8:18));
    assert_eq(u8:6, gcd_binary(u8:18, u8:48));
}

#[quickcheck(test_count=50000)]
fn prop_gcd_equal(a: u32, b: u32) -> bool { gcd_euclidean<32>(a, b) == gcd_binary<32>(a, b) }

#[test]
proc gcd_euclidean_proc_test {
    request_s: chan<(u8, u8)> out,
    result_r: chan<u8> in,
    terminator: chan<bool> out,
}

impl gcd_euclidean_proc_test {
    fn new(terminator: chan<bool> out) -> Self {
        let (request_s, request_r) = chan<(u8, u8)>("request");
        let (result_s, result_r) = chan<u8>("result");
        gcd_euclidean_proc<u32:8>::new(request_r, result_s).spawn();
        Self { request_s, result_r, terminator }
    }

    fn next(self) {
        let tok = send(join(), self.request_s, (u8:48, u8:18));
        let (tok, result) = recv(tok, self.result_r);
        assert_eq(result, u8:6);

        // Same inputs in the other order, and the edge cases b == 0 and a == 0.
        let tok = send(tok, self.request_s, (u8:18, u8:48));
        let (tok, result) = recv(tok, self.result_r);
        assert_eq(result, u8:6);

        let tok = send(tok, self.request_s, (u8:7, u8:0));
        let (tok, result) = recv(tok, self.result_r);
        assert_eq(result, u8:7);

        let tok = send(tok, self.request_s, (u8:0, u8:9));
        let (tok, result) = recv(tok, self.result_r);
        assert_eq(result, u8:9);

        let tok = send(tok, self.terminator, true);
    }
}
