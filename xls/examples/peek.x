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

// Minimal peek and wait examples for development and testing purposes.

#![feature(type_inference_v2)]

proc Peek {
    req_r: chan<u32> in;
    resp_s: chan<u32> out;

    config(req_r: chan<u32> in, resp_s: chan<u32> out) { (req_r, resp_s) }

    init {  }

    next(state: ()) {
        // Packets above this value are received; the others stay queued.
        const PACKET_THRESHOLD = u32:4;
        let (tok, packet, valid) = peek(join(), req_r, u32:0);
        let handle_packet = packet > PACKET_THRESHOLD;
        let (tok, packet) = recv_if(tok, req_r, valid && handle_packet, 0);
        send_if(tok, resp_s, valid, packet);
    }
}

#[test_proc]
proc PeekTest {
    req_s: chan<u32> out;
    resp_r: chan<u32> in;
    terminator: chan<bool> out;

    config(terminator: chan<bool> out) {
        let (req_s, req_r) = chan<u32>("req");
        let (resp_s, resp_r) = chan<u32>("resp");
        spawn Peek(req_r, resp_s);

        (req_s, resp_r, terminator)
    }

    init {  }

    next(state: ()) {
        // First packet which should be passed through.
        const FIRST_PACKET_DATA = u32:5;
        let tok = send(join(), req_s, FIRST_PACKET_DATA);
        let (tok, packet) = recv(tok, resp_r);
        assert_eq(packet, FIRST_PACKET_DATA);

        // Second packet which should be ignored.
        const SECOND_PACKET_DATA = u32:3;
        let tok = send(tok, req_s, SECOND_PACKET_DATA);
        let (tok, packet) = recv(tok, resp_r);
        assert_eq(packet, u32:0);

        send(tok, terminator, true);
    }
}

// Sends each received value with a peek at the value queued behind it.
proc PeekAfterReceive {
    req_r: chan<u32> in;
    resp_s: chan<(u32, u32, bool)> out;

    config(req_r: chan<u32> in, resp_s: chan<(u32, u32, bool)> out) { (req_r, resp_s) }

    init {  }

    next(state: ()) {
        let (tok, received) = recv(join(), req_r);
        let (tok, peeked, valid) = peek(tok, req_r, u32:0);
        send(tok, resp_s, (received, peeked, valid));
    }
}

#[test_proc]
proc PeekAfterReceiveTest {
    req_s: chan<u32> out;
    resp_r: chan<(u32, u32, bool)> in;
    terminator: chan<bool> out;

    config(terminator: chan<bool> out) {
        let (req_s, req_r) = chan<u32>("req");
        let (resp_s, resp_r) = chan<(u32, u32, bool)>("resp");
        spawn PeekAfterReceive(req_r, resp_s);

        (req_s, resp_r, terminator)
    }

    init {  }

    next(state: ()) {
        const FIRST_PACKET_DATA = u32:1;
        const SECOND_PACKET_DATA = u32:2;
        let tok = send(join(), req_s, FIRST_PACKET_DATA);
        let tok = send(tok, req_s, SECOND_PACKET_DATA);

        // The second packet may not be queued yet, but the peek never sees the
        // first one.
        let (tok, (received, peeked, valid)) = recv(tok, resp_r);
        assert_eq(received, FIRST_PACKET_DATA);
        assert!(!valid || peeked == SECOND_PACKET_DATA, "peeked_wrong_value");

        // Nothing follows the second packet.
        let (tok, response) = recv(tok, resp_r);
        assert_eq(response, (SECOND_PACKET_DATA, u32:0, false));

        send(tok, terminator, true);
    }
}
