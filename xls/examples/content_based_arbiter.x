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

#![feature(type_inference_v2)]

import std;

type Priority = u8;

struct Packet {
    priority: Priority,  // 0 is the highest prio
    data: u32,
}

struct PeekContentBasedArbiterState { enabled: bool }

fn highest_priority_packet<N: u32>(storage: Packet[N], storage_valid: bool[N]) -> (Packet, u32) {
    let (init_packet, init_idx) = for (i, (packet, idx)): (u32, (Packet, u32)) in 0..N {
        let i = N - i - 1;
        if storage_valid[i] { (storage[i], i) } else { (packet, idx) }
    }((zero!<Packet>(), u32:0));

    for (i, (packet, idx)): (u32, (Packet, u32)) in 0..N {
        let has_priority = storage_valid[i] && (storage[i].priority < packet.priority);
        if has_priority { (storage[i], i) } else { (packet, idx) }
    }((init_packet, init_idx))
}

pub proc PeekContentBasedArbiter<N: u32> {
    type State = PeekContentBasedArbiterState;
    enable_r: chan<bool> in;
    enable_comp_s: chan<()> out;
    inputs_r: chan<Packet>[N] in;
    output_s: chan<Packet> out;

    config(enable_r: chan<bool> in, enable_comp_s: chan<()> out, inputs_r: chan<Packet>[N] in,
           output_s: chan<Packet> out) {
        (enable_r, enable_comp_s, inputs_r, output_s)
    }

    init { zero!<State>() }

    next(state: State) {
        let (recv_en_tok, enabled, enabled_valid) =
            recv_non_blocking(join(), enable_r, state.enabled);
        let send_en_tok = send_if(recv_en_tok, enable_comp_s, enabled_valid, ());

        if state.enabled {
            let (storage, storage_valid, peek_in_tok) =
                const for (i, (storage, storage_valid, prev_tok)) in 0..N {
                    let (tok, data, data_valid) = peek(join(), inputs_r[i], zero!<Packet>());
                    if data_valid {
                        (
                            update(storage, i, data), update(storage_valid, i, data_valid),
                            join(prev_tok, tok),
                        )
                    } else {
                        (storage, storage_valid, join(prev_tok, tok))
                    }
                }((Packet[N]:[zero!<Packet>(), ...], bool[N]:[false, ...], join()));

            let (packet, idx) = highest_priority_packet(storage, storage_valid);

            let has_value = or_reduce(std::convert_to_bits_msb0(storage_valid));
            let recv_in_tok = const for (i, tok): (u32, token) in 0..N {
                let (tok, _) =
                    recv_if(peek_in_tok, inputs_r[i], has_value && (idx == i), zero!<Packet>());
                tok
            }(peek_in_tok);
            let sent_out_tok = send_if(recv_in_tok, output_s, has_value, packet);
        };
        State { enabled }
    }
}

const INPUT_COUNT = u32:3;

proc PeekContentBasedArbiterInst {
    config(enable_r: chan<bool> in, enable_comp_s: chan<()> out,
           inputs_r: chan<Packet>[INPUT_COUNT] in, output_s: chan<Packet> out) {
        spawn PeekContentBasedArbiter<INPUT_COUNT>(enable_r, enable_comp_s, inputs_r, output_s);
    }

    init {  }

    next(state: ()) {  }
}

#[test_proc]
proc PeekContentBasedArbiterTest {
    terminator: chan<bool> out;
    enable_s: chan<bool> out;
    enable_comp_r: chan<()> in;
    inputs_s: chan<Packet>[INPUT_COUNT] out;
    output_r: chan<Packet> in;

    config(terminator: chan<bool> out) {
        let (enable_s, enable_r) = chan<bool>("enable");
        let (enable_comp_s, enable_comp_r) = chan<()>("enable_comp");
        let (inputs_s, inputs_r) = chan<Packet>[INPUT_COUNT]("inputs");
        let (output_s, output_r) = chan<Packet>("output");

        spawn PeekContentBasedArbiter<INPUT_COUNT>(enable_r, enable_comp_s, inputs_r, output_s);
        (terminator, enable_s, enable_comp_r, inputs_s, output_r)
    }

    init {  }

    next(state: ()) {
        const PACKETS_PER_INPUT = u32:3;
        // Input queues, head first.
        const INPUTS = Packet[PACKETS_PER_INPUT][INPUT_COUNT]:[
            [
                Packet { priority: 3, data: 2 }, Packet { priority: 5, data: 5 },
                Packet { priority: 7, data: 6 },
            ],
            [
                Packet { priority: 2, data: 0 }, Packet { priority: 0, data: 1 },
                Packet { priority: 3, data: 3 },
            ],
            [
                Packet { priority: 4, data: 4 }, Packet { priority: 7, data: 7 },
                Packet { priority: 0, data: 8 },
            ],
        ];

        // The arbiter forwards the head with the lowest priority value; ties go
        // to the lowest input index.
        const EXPECTED = Packet[INPUT_COUNT * PACKETS_PER_INPUT]:[
            Packet { priority: 2, data: 0 }, Packet { priority: 0, data: 1 },
            Packet { priority: 3, data: 2 }, Packet { priority: 3, data: 3 },
            Packet { priority: 4, data: 4 }, Packet { priority: 5, data: 5 },
            Packet { priority: 7, data: 6 }, Packet { priority: 7, data: 7 },
            Packet { priority: 0, data: 8 },
        ];

        let tok = send(join(), enable_s, true);
        let (tok, _) = recv(tok, enable_comp_r);

        let tok = const for (i, tok): (u32, token) in 0..INPUT_COUNT {
            const for (j, tok): (u32, token) in 0..PACKETS_PER_INPUT {
                send(tok, inputs_s[i], INPUTS[i][j])
            }(tok)
        }(tok);

        let tok = const for (i, tok): (u32, token) in 0..INPUT_COUNT * PACKETS_PER_INPUT {
            let (tok, packet) = recv(tok, output_r);
            assert_eq(packet, EXPECTED[i]);
            tok
        }(tok);

        send(tok, terminator, true);
    }
}
