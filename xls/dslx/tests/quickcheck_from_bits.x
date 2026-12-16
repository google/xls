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

enum Opcode : u2 {
    ADD = 0,
    SUB = 1,
    MUL = 2,
    DIV = 3,
}

#[derive(ToBits, FromBits)]
struct Operation { opcode: Opcode, offset: s3 }

#[derive(ToBits, FromBits)]
struct Packet { op: Operation, flags: (bool, bool[2]) }

#[quickcheck(exhaustive)]
fn prop_packet_round_trip(p: Packet) -> bool { Packet::from_bits(p.to_bits()) == p }

#[quickcheck(exhaustive)]
fn prop_bits_round_trip(x: u8) -> bool { Packet::from_bits(x).to_bits() == x }
