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

#![feature(generics)]
#![feature(traits)]

import xls.dslx.tests.trait_constant_cfg;

pub trait Cfg {
    const WIDTH: u32 = u32:8;
    const OFFSET: u32 = u32:1;
    // Derived from the implementing type's values, not the defaults.
    const TOTAL: u32 = Self::WIDTH + Self::OFFSET;
}

struct CfgDefault {}

impl Cfg for CfgDefault {}

struct CfgSingleChanged {}

impl Cfg for CfgSingleChanged {
    const WIDTH: u32 = u32:32;
}

struct CfgAllChanged {}

impl Cfg for CfgAllChanged {
    const WIDTH: u32 = u32:64;
    const OFFSET: u32 = u32:4;
}

struct ImportedCfg {}

impl trait_constant_cfg::ToImportCfg for ImportedCfg {
    const WIDTH: u32 = u32:16;
}

// Overrides the imported enum-typed constant with another imported enum value.
struct ImportedSubCfg {}

impl trait_constant_cfg::ToImportCfg for ImportedSubCfg {
    const MODE = trait_constant_cfg::Mode::SUB;
}

fn offset_by<T: type>(x: u8) -> uN[T::WIDTH] { (x as uN[T::WIDTH] + T::OFFSET as uN[T::WIDTH]) }

// Applies the configured offset in the configured direction.
fn apply_offset<T: type>(x: u8) -> u8 {
    match T::MODE {
        trait_constant_cfg::Mode::ADD => x + T::OFFSET as u8,
        trait_constant_cfg::Mode::SUB => x - T::OFFSET as u8,
    }
}

fn main(x: u8) -> (u8, u32, u64, u16) {
    (
        offset_by<CfgDefault>(x), offset_by<CfgSingleChanged>(x), offset_by<CfgAllChanged>(x),
        offset_by<ImportedCfg>(x),
    )
}

#[test]
fn constants_test() {
    assert_eq(CfgDefault::WIDTH, u32:8);
    assert_eq(CfgDefault::OFFSET, u32:1);
    assert_eq(CfgSingleChanged::WIDTH, u32:32);
    assert_eq(CfgSingleChanged::OFFSET, u32:1);
    assert_eq(CfgAllChanged::WIDTH, u32:64);
    assert_eq(CfgAllChanged::OFFSET, u32:4);
    assert_eq(ImportedCfg::WIDTH, u32:16);
    assert_eq(ImportedCfg::OFFSET, u32:5);
}

#[test]
fn main_test() { assert_eq(main(u8:5), (u8:6, u32:6, u64:9, u16:10)); }

#[test]
fn imported_enum_test() {
    assert_eq(ImportedCfg::MODE, trait_constant_cfg::Mode::ADD);
    assert_eq(ImportedSubCfg::MODE, trait_constant_cfg::Mode::SUB);
    assert_eq(apply_offset<ImportedCfg>(u8:10), u8:15);
    assert_eq(apply_offset<ImportedSubCfg>(u8:10), u8:5);
}

#[test]
fn self_dependent_default_test() {
    assert_eq(CfgDefault::TOTAL, u32:9);
    assert_eq(CfgSingleChanged::TOTAL, u32:33);
    assert_eq(CfgAllChanged::TOTAL, u32:68);
    assert_eq(ImportedCfg::TOTAL, u32:21);
    assert_eq(ImportedSubCfg::TOTAL, u32:17);
}
