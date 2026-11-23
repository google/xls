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

#![feature(traits)]

// How a configuration applies its offset.
pub enum Mode : u1 {
    ADD = 0,
    SUB = 1,
}

pub trait ToImportCfg {
    const WIDTH: u32 = u32:12;
    const OFFSET: u32 = u32:5;
    const MODE: Mode = Mode::ADD;
    // Derived from the implementing type's values, not the defaults.
    const TOTAL: u32 = Self::WIDTH + Self::OFFSET;
}
