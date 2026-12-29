#
# Copyright 2026 The XLS Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for xls.tools.area_info_main."""

import subprocess

from xls.common import runfiles
from xls.common import test_base
from xls.estimators.area_model import area_info_pb2
from xls.ir import op_pb2

AREA_INFO_MAIN_PATH = runfiles.get_path('xls/tools/area_info_main')

# The unit area model: 1 per logic op and per register bit, 0 for ports.
NOT_ADD_IR = """package not_add

file_number 0 "{source_path}"

top fn not_add(x: bits[32], y: bits[32]) -> bits[32] {{
  sum: bits[32] = add(x, y, pos=[(0,1,2)])
  ret not_sum: bits[32] = not(sum, pos=[(0,2,2)])
}}

fn other(x: bits[8]) -> bits[8] {{
  ret neg_x: bits[8] = neg(x)
}}
"""
NOT_ADD_SOURCE = """fn not_add(x: u32, y: u32) -> u32 {
  let sum = x + y;
  !sum
}
"""
# The child block is instantiated twice; each instance has a 4-bit register.
INSTANTIATING_BLOCK_IR = """package inst_pkg

block child(clk: clock, a: bits[4], b: bits[4]) {
  reg a_d(bits[4])
  a: bits[4] = input_port(name=a)
  a_d_write: () = register_write(a, register=a_d)
  a_d: bits[4] = register_read(register=a_d)
  not_a: bits[4] = not(a_d)
  b: () = output_port(not_a, name=b)
}

top block parent(clk: clock, x: bits[4], out: bits[4]) {
  instantiation c0(block=child, kind=block)
  instantiation c1(block=child, kind=block)
  x: bits[4] = input_port(name=x)
  c0_a: () = instantiation_input(x, instantiation=c0, port_name=a)
  c0_b: bits[4] = instantiation_output(instantiation=c0, port_name=b)
  c1_a: () = instantiation_input(c0_b, instantiation=c1, port_name=a)
  c1_b: bits[4] = instantiation_output(instantiation=c1, port_name=b)
  out: () = output_port(c1_b, name=out)
}
"""

# Two instances, a and b, of a block containing a FIFO.
FIFO_IN_CHILDREN_IR = """package fifo_children_pkg

block with_fifo(x: bits[4], out: bits[4]) {
  instantiation f(data_type=bits[4], depth=1, bypass=false, register_push_outputs=false, register_pop_outputs=false, kind=fifo)
  x: bits[4] = input_port(name=x)
  f_push: () = instantiation_input(x, instantiation=f, port_name=push_data)
  f_pop: bits[4] = instantiation_output(instantiation=f, port_name=pop_data)
  out: () = output_port(f_pop, name=out)
}

top block two(x: bits[4], out: bits[4]) {
  instantiation a(block=with_fifo, kind=block)
  instantiation b(block=with_fifo, kind=block)
  x: bits[4] = input_port(name=x)
  a_x: () = instantiation_input(x, instantiation=a, port_name=x)
  a_out: bits[4] = instantiation_output(instantiation=a, port_name=out)
  b_x: () = instantiation_input(a_out, instantiation=b, port_name=x)
  b_out: bits[4] = instantiation_output(instantiation=b, port_name=out)
  out: () = output_port(b_out, name=out)
}
"""

# Sends the inverse of each 4-bit value received on `in` on `out`; no state.
STATELESS_PROC_IR = """package stateless_pkg

chan in(bits[4], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan out(bits[4], id=1, kind=streaming, ops=send_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)

top proc inv(init={}) {
  tok: token = literal(value=token)
  rcv: (token, bits[4]) = receive(tok, channel=in)
  rcv_tok: token = tuple_index(rcv, index=0)
  x: bits[4] = tuple_index(rcv, index=1)
  nx: bits[4] = not(x)
  snd: token = send(rcv_tok, nx, channel=out)
}
"""

# Accumulates 4-bit values received on `in` and sends each sum on `out`.
PROC_IR = """package proc_pkg

chan in(bits[4], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan out(bits[4], id=1, kind=streaming, ops=send_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)

top proc acc(sum: bits[4], init={0}) {
  tok: token = literal(value=token)
  rcv: (token, bits[4]) = receive(tok, channel=in)
  rcv_tok: token = tuple_index(rcv, index=0)
  x: bits[4] = tuple_index(rcv, index=1)
  sum: bits[4] = state_read(state_element=sum)
  next_sum: bits[4] = add(sum, x)
  snd: token = send(rcv_tok, next_sum, channel=out)
  sum_update: () = next_value(param=sum, value=next_sum)
}
"""


# A proc network with proc-scoped channels, which needs codegen 1.5.
PROC_NETWORK_IR = """package net_pkg

proc child<in_c: bits[4] in, out_c: bits[4] out>(init={}) {
  chan_interface in_c(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  chan_interface out_c(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  tok: token = literal(value=token)
  rcv: (token, bits[4]) = receive(tok, channel=in_c)
  rtok: token = tuple_index(rcv, index=0)
  x: bits[4] = tuple_index(rcv, index=1)
  nx: bits[4] = not(x)
  snd: token = send(rtok, nx, channel=out_c)
}

top proc parent<a: bits[4] in, b: bits[4] out>(init={}) {
  chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  chan_interface b(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  proc_instantiation c0(a, b, proc=child)
}
"""


class AreaInfoMainTest(test_base.TestCase):

  def test_function_by_op_and_source_line(self):
    """Breaks a function's area down by op, source line and node."""
    source_file = self.create_tempfile(content=NOT_ADD_SOURCE)
    ir_file = self.create_tempfile(
        content=NOT_ADD_IR.format(source_path=source_file.full_path)
    )
    output = subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=unit',
        '--per_node',
        ir_file.full_path,
    ]).decode('utf-8')
    self.assertIn(
        'not_add: total 2.0 um2 = logic 2.0 + registers 0.0 (0 bits)', output
    )
    self.assertIn('1.0 um2   50.0%  add', output)
    self.assertIn('1.0 um2   50.0%  not', output)
    self.assertIn('Logic area by source line:', output)
    self.assertIn(f'{source_file.full_path}:2  let sum = x + y;', output)
    self.assertIn(f'{source_file.full_path}:3  !sum', output)
    self.assertRegex(output, r'add\s+32 bits  sum  ')
    self.assertNotIn('<no source location>', output)
    self.assertNotIn('input_port', output)
    self.assertNotIn('output_port', output)
    # With asap7 the add is larger than the not, so it is the only row kept.
    output = subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=asap7',
        '--top_n=1',
        ir_file.full_path,
    ]).decode('utf-8')
    self.assertRegex(output, r'%  add\n')
    self.assertNotIn('%  not', output)

  def test_proto_out(self):
    """Writes the estimates of each node to --proto_out."""
    source_file = self.create_tempfile(content=NOT_ADD_SOURCE)
    ir_file = self.create_tempfile(
        content=NOT_ADD_IR.format(source_path=source_file.full_path)
    )
    proto_file = self.create_tempfile()
    subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=unit',
        f'--proto_out={proto_file.full_path}',
        ir_file.full_path,
    ])
    proto = area_info_pb2.AreaInfoProto.FromString(proto_file.read_bytes())
    self.assertEqual(proto.top, 'not_add')
    self.assertEqual(proto.area_model, 'unit')
    self.assertEqual(proto.total_area_um2, 2.0)
    self.assertEqual(proto.logic_area_um2, 2.0)
    self.assertEqual(proto.register_area_um2, 0.0)
    nodes = {node.name: node for node in proto.nodes}
    self.assertEqual(set(nodes), {'x', 'y', 'sum', 'not_sum', 'out'})
    self.assertEqual(nodes['sum'].op, op_pb2.OP_ADD)
    self.assertEqual(nodes['sum'].bit_count, 32)
    self.assertEqual(nodes['sum'].area_um2, 1.0)
    self.assertEqual(nodes['sum'].source_file, source_file.full_path)
    self.assertEqual(nodes['sum'].source_line, 1)
    self.assertEqual(nodes['x'].op, op_pb2.OP_INPUT_PORT)
    self.assertEqual(nodes['x'].source_file, '')

  def test_instantiated_blocks(self):
    """Counts each instance of an instantiated block separately."""
    ir_file = self.create_tempfile(content=INSTANTIATING_BLOCK_IR)
    proto_file = self.create_tempfile()
    output = subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=unit',
        '--per_node',
        f'--proto_out={proto_file.full_path}',
        ir_file.full_path,
    ]).decode('utf-8')
    self.assertIn(
        'parent: total 10.0 um2 = logic 2.0 + registers 8.0 (8 bits)', output
    )
    self.assertRegex(output, r'not\s+4 bits  c0::not_a  ')
    self.assertRegex(output, r'not\s+4 bits  c1::not_a  ')
    proto = area_info_pb2.AreaInfoProto.FromString(proto_file.read_bytes())
    not_nodes = [n.instance for n in proto.nodes if n.op == op_pb2.OP_NOT]
    self.assertEqual(not_nodes, ['c0', 'c1'])
    self.assertEqual(proto.register_bits, 8)
    self.assertEqual(proto.register_area_um2, 8.0)

  def test_fifo_in_instantiated_blocks(self):
    """Reports FIFO instantiations as not modeled, after the summary."""
    ir_file = self.create_tempfile(content=FIFO_IN_CHILDREN_IR)
    output = subprocess.check_output(
        [AREA_INFO_MAIN_PATH, '--area_model=unit', ir_file.full_path]
    ).decode('utf-8')
    self.assertIn('two: total 0.0 um2 = logic 0.0', output)
    self.assertIn('Area of fifo instantiation a::f is not modeled.', output)
    self.assertIn('Area of fifo instantiation b::f is not modeled.', output)
    self.assertLess(output.index('two: total'), output.index('Area of fifo'))

  def test_proc_generated_block(self):
    """Counts the registers of the block generated from a proc."""
    ir_file = self.create_tempfile(content=PROC_IR)
    output = subprocess.check_output(
        [AREA_INFO_MAIN_PATH, '--area_model=unit', ir_file.full_path]
    ).decode('utf-8')
    # The state, plus flopped data and valid bits of both channels.
    self.assertIn('registers 14.0 (14 bits)', output)

  def test_combinational_proc(self):
    """Generates a proc in one stage, or combinationally if requested."""
    ir_file = self.create_tempfile(content=STATELESS_PROC_IR)
    output = subprocess.check_output(
        [AREA_INFO_MAIN_PATH, '--area_model=unit', ir_file.full_path]
    ).decode('utf-8')
    # One pipeline stage flops both channels' data and valid bits.
    self.assertIn('registers 10.0 (10 bits)', output)
    output = subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=unit',
        '--generator=combinational',
        ir_file.full_path,
    ]).decode('utf-8')
    self.assertIn('registers 0.0 (0 bits)', output)

  def test_pipelined_function(self):
    """Counts the pipeline registers of a function with --pipeline_stages."""
    ir_file = self.create_tempfile(
        content=NOT_ADD_IR.format(source_path='missing.x')
    )
    output = subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=unit',
        '--pipeline_stages=2',
        ir_file.full_path,
    ]).decode('utf-8')
    # Flopped inputs (64 bits) and output (32), and the sum between stages.
    self.assertIn('registers 128.0 (128 bits)', output)

  def test_delay_model_defaults_to_area_model(self):
    """Schedules with the delay model of the area model's name by default."""
    ir_file = self.create_tempfile(
        content=NOT_ADD_IR.format(source_path='missing.x')
    )
    # The add fits in 500 ps with the asap7 delay model but not with sky130.
    result = subprocess.run(
        [
            AREA_INFO_MAIN_PATH,
            '--area_model=sky130',
            '--clock_period_ps=500',
            ir_file.full_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertNotEqual(result.returncode, 0)
    self.assertIn('Unable to schedule', result.stderr)
    output = subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=sky130',
        '--delay_model=asap7',
        '--clock_period_ps=500',
        ir_file.full_path,
    ]).decode('utf-8')
    self.assertIn('[sky130 model]', output)

  def test_area_model_without_delay_model(self):
    """Accepts an area model that has no delay model of the same name."""
    # No delay model has this name, so the one-stage proc uses the unit one.
    flag = '--area_model=unit_with_default_recursive_op_handling'
    function_file = self.create_tempfile(
        content=NOT_ADD_IR.format(source_path='missing.x')
    )
    output = subprocess.check_output(
        [AREA_INFO_MAIN_PATH, flag, function_file.full_path]
    ).decode('utf-8')
    self.assertIn('not_add: total 2.0 um2', output)
    proc_file = self.create_tempfile(content=PROC_IR)
    output = subprocess.check_output(
        [AREA_INFO_MAIN_PATH, flag, proc_file.full_path]
    ).decode('utf-8')
    self.assertIn('acc: total', output)

  def test_proc_network(self):
    """Analyzes a proc network with proc-scoped channels."""
    ir_file = self.create_tempfile(content=PROC_NETWORK_IR)
    output = subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=unit',
        '--per_node',
        ir_file.full_path,
    ]).decode('utf-8')
    self.assertIn('parent: total', output)
    self.assertRegex(output, r'not\s+4 bits  \S+::nx  ')

  def test_top_flag_and_unreadable_source(self):
    """Analyzes --top, and prints no text for an unreadable source file."""
    ir_file = self.create_tempfile(
        content=NOT_ADD_IR.format(source_path='missing.x')
    )
    output = subprocess.check_output(
        [AREA_INFO_MAIN_PATH, '--area_model=unit', ir_file.full_path]
    ).decode('utf-8')
    self.assertIn('missing.x:2  \n', output)
    output = subprocess.check_output([
        AREA_INFO_MAIN_PATH,
        '--area_model=unit',
        '--top=other',
        '--per_node',
        ir_file.full_path,
    ]).decode('utf-8')
    self.assertIn('other: total 1.0 um2', output)
    self.assertIn('<no source location>', output)
    self.assertNotIn('source line:', output)


if __name__ == '__main__':
  test_base.main()
