#![feature(use_syntax)]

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

// Names bound by `use` as type arguments of macros and as module paths to
// parametric structs.
use xls::dslx::tests::mod_use_members_lib;

use xls::dslx::tests::mod_use_members_lib::S;

fn main(x: u8) -> (S, S, u8, u32) {
    let zero = zero!<S>();
    let ones = all_ones!<S>();
    let p = mod_use_members_lib::P<u32:8> { x };
    (zero, ones, p.x, mod_use_members_lib::P<u32:8>::WIDTH)
}

#[test]
fn test_main() {
    let (zero, ones, x, width) = main(u8:5);
    assert_eq(zero.x, u32:0);
    assert_eq(ones.x, all_ones!<u32>());
    assert_eq(x, u8:5);
    assert_eq(width, u32:8);
}
