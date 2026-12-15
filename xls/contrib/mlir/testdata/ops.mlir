// RUN: xls_opt %s --split-input-file --verify-diagnostics -- 2>&1 | FileCheck %s

// CHECK-LABEL: func @identity
func.func @identity(%arg0: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.identity %arg0
  %0 = "xls.identity"(%arg0) : (tensor<32xi8>) -> tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @not
func.func @not(%arg0: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.not %arg0
  %0 = xls.not %arg0 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @and
func.func @and(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.and %arg0, %arg1
  %0 = xls.and %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @or
func.func @or(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.or %arg0, %arg1
  %0 = xls.or %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @xor
func.func @xor(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.xor %arg0, %arg1
  %0 = xls.xor %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @neg
func.func @neg(%arg0: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.neg %arg0
  %0 = xls.neg %arg0 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @add
func.func @add(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.add %arg0, %arg1
  %0 = xls.add %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @smul
func.func @smul(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.smul %arg0, %arg1
  %0 = xls.smul %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @umul
func.func @umul(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.umul %arg0, %arg1
  %0 = xls.umul %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @sdiv
func.func @sdiv(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.sdiv %arg0, %arg1
  %0 = xls.sdiv %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @smod
func.func @smod(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.smod %arg0, %arg1
  %0 = xls.smod %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @sub
func.func @sub(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.sub %arg0, %arg1
  %0 = xls.sub %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @udiv
func.func @udiv(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.udiv %arg0, %arg1
  %0 = xls.udiv %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @umod
func.func @umod(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.umod %arg0, %arg1
  %0 = xls.umod %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}


// CHECK-LABEL: func @eq
func.func @eq(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.eq %arg0, %arg1
  %0 = xls.eq %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @ne
func.func @ne(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.ne %arg0, %arg1
  %0 = xls.ne %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @slt
func.func @slt(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.slt %arg0, %arg1
  %0 = xls.slt %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @sle
func.func @sle(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.sle %arg0, %arg1
  %0 = xls.sle %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @sgt
func.func @sgt(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.sgt %arg0, %arg1
  %0 = xls.sgt %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @sge
func.func @sge(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.sge %arg0, %arg1
  %0 = xls.sge %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @ult
func.func @ult(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.ult %arg0, %arg1
  %0 = xls.ult %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @ule
func.func @ule(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.ule %arg0, %arg1
  %0 = xls.ule %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @ugt
func.func @ugt(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.ugt %arg0, %arg1
  %0 = xls.ugt %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @uge
func.func @uge(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi1> {
  // CHECK: xls.uge %arg0, %arg1
  %0 = xls.uge %arg0, %arg1 : (tensor<32xi8>, tensor<32xi8>) -> tensor<32xi1>
  return %0 : tensor<32xi1>
}

// CHECK-LABEL: func @shll
func.func @shll(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.shll %arg0, %arg1
  %0 = xls.shll %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @shra
func.func @shra(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.shra %arg0, %arg1
  %0 = xls.shra %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @shrl
func.func @shrl(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.shrl %arg0, %arg1
  %0 = xls.shrl %arg0, %arg1 : tensor<32xi8>
  return %0 : tensor<32xi8>
}

// CHECK-LABEL: func @zero_ext
func.func @zero_ext(%arg0: tensor<32xi8>) -> tensor<32xi32> {
  // CHECK: xls.zero_ext %arg0
  %0 = xls.zero_ext %arg0 : (tensor<32xi8>) ->tensor<32xi32>
  return %0 : tensor<32xi32>
}

// CHECK-LABEL: func @sign_ext
func.func @sign_ext(%arg0: tensor<32xi8>) -> tensor<32xi32> {
  // CHECK: xls.sign_ext %arg0
  %0 = xls.sign_ext %arg0 : (tensor<32xi8>) ->tensor<32xi32>
  return %0 : tensor<32xi32>
}

// CHECK-LABEL: func @tuple
func.func @tuple(%arg0: i32, %arg1: tensor<2xi8>) -> tuple<i32, tensor<2xi8>> {
  // CHECK: "xls.tuple"(%arg0, %arg1)
  %0 = "xls.tuple"(%arg0, %arg1) : (i32, tensor<2xi8>) -> tuple<i32, tensor<2xi8>>
  return %0 : tuple<i32, tensor<2xi8>>
}

// CHECK-LABEL: func @tuple_index
func.func @tuple_index(%arg0: tuple<i32, tensor<2xi8>>) -> i32 {
  // CHECK: "xls.tuple_index"(%arg0)
  // CHECK-SAME: index = 0 : i64
  %0 = "xls.tuple_index"(%arg0) { index = 0 : i64 } : (tuple<i32, tensor<2xi8>>) -> i32
  return %0 : i32
}

// CHECK-LABEL: func @bit_slice
func.func @bit_slice(%arg0: i32) -> i8 {
  // CHECK: xls.bit_slice %arg0 <start = 8, width = 8> : (i32) -> i8
  %0 = xls.bit_slice %arg0 <start = 8, width = 8> : (i32) -> i8
  return %0 : i8
}

// CHECK-LABEL: func @bit_slice_update
func.func @bit_slice_update(%arg0: i32, %arg1: i32, %arg2: i7) -> i32 {
  // CHECK: xls.bit_slice_update
  %0 = "xls.bit_slice_update"(%arg0, %arg1, %arg2) : (i32, i32, i7) -> i32
  return %0 : i32
}

// CHECK-LABEL: func @dynamic_bit_slice
func.func @dynamic_bit_slice(%arg0: i32, %arg1: i32) -> i7 {
  // CHECK: xls.dynamic_bit_slice
  %0 = "xls.dynamic_bit_slice"(%arg0, %arg1) { width = 7 : i64 } : (i32, i32) -> i7
  return %0 : i7
}

// CHECK-LABEL: func @concat
func.func @concat(%arg0: i32, %arg1: i32) -> i64 {
  // CHECK: xls.concat
  %0 = xls.concat %arg0, %arg1 : (i32, i32) -> i64
  return %0 : i64
}

// CHECK-LABEL: reverse
func.func @reverse(%arg0: i32) -> i32 {
  // CHECK: xls.reverse
  %0 = xls.reverse %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: decode
func.func @decode(%arg0: i4) -> i16 {
  // CHECK: xls.decode %arg0 <width = 16> : (i4) -> i16
  %0 = xls.decode %arg0 <width = 16> : (i4) -> i16
  return %0 : i16
}

// CHECK-LABEL: encode
func.func @encode(%arg0: i16) -> i4 {
  // CHECK: xls.encode
  %0 = xls.encode %arg0 : (i16) -> i4
  return %0 : i4
}

// CHECK-LABEL: one_hot
func.func @one_hot(%arg0: i4) -> i5 {
  // CHECK: xls.one_hot %arg0 <lsb_prio = true> : (i4) -> i5
  %0 = xls.one_hot %arg0 <lsb_prio = true> : (i4) -> i5
  return %0 : i5
}

// CHECK-LABEL: sel_pow2
func.func @sel_pow2(%arg0: i16, %arg1: i32, %arg2: i32) -> i32 {
  %0 = xls.sel %arg0 in [%arg1, %arg2] : (i16, [i32, i32]) -> i32
  // CHECK: xls.sel
  return %0 : i32
}

// CHECK-LABEL: sel_nonpow2
func.func @sel_nonpow2(%arg0: i16, %arg1: i32, %arg2: i32, %arg3: i32) -> i32 {
  %0 = xls.sel %arg0 in [%arg1, %arg2, %arg3] else %arg1 : (i16, [i32, i32, i32], i32) -> i32
  // CHECK: xls.sel
  return %0 : i32
}

// CHECK-LABEL: one_hot_sel
func.func @one_hot_sel(%arg0: i16, %arg1: i32, %arg2: i32) -> i32 {
  // CHECK: xls.one_hot_sel
  %0 = "xls.one_hot_sel"(%arg0, %arg1, %arg2) : (i16, i32, i32) -> i32
  return %0 : i32
}

// CHECK-LABEL: priority_sel
func.func @priority_sel(%arg0: i16, %arg1: i32, %arg2: i32) -> i32 {
  // CHECK: xls.priority_sel
  %0 = "xls.priority_sel"(%arg0, %arg1, %arg2) : (i16, i32, i32) -> i32
  return %0 : i32
}

func.func @counted_for_apply(%arg0: i32, %arg1: i10, %arg2: i8, %arg3: i9) -> i32 {
  return %arg0 : i32
}

// CHECK-LABEL: counted_for
func.func @counted_for(%arg0: i10, %arg1: i8, %arg2: i9) -> i32 {
  // CHECK: xls.counted_for
  %0 = "xls.counted_for"(%arg0, %arg1, %arg2) { trip_count = 2 : i64, to_apply = @counted_for_apply } : (i10, i8, i9) -> i32
  return %0 : i32
}

// CHECK-LABEL: after_all
func.func @after_all(%arg0: !xls.token, %arg1: !xls.token) -> !xls.token {
  %0 = xls.after_all %arg0, %arg1 : !xls.token
  return %0 : !xls.token
}

// CHECK-LABEL: array
func.func @array(%arg0: i32, %arg1: i32) -> !xls.array<2 x i32> {
  // CHECK: xls.array
  %0 = xls.array %arg0, %arg1 : (i32, i32) -> !xls.array<2 x i32>
  return %0 : !xls.array<2 x i32>
}

// CHECK-LABEL: multidim_array
func.func @multidim_array(%arg0: tensor<3xi32>, %arg1: tensor<3xi32>) -> !xls.array<2 x tensor<3 x i32>> {
  // CHECK: xls.array
  %0 = xls.array %arg0, %arg1 : (tensor<3xi32>, tensor<3xi32>) -> !xls.array<2 x tensor<3 x i32>>
  return %0 : !xls.array<2 x tensor<3 x i32>>
}

// -----
func.func @mismatch_num_elements_array(%arg0: i32, %arg1: i32) -> !xls.array<2 x 3 x i32> {
  // expected-error@+1 {{mismatch between op element counts}}
  %0 = xls.array %arg0, %arg1 : (i32, i32) -> !xls.array<2 x 3 x i32>
  return %0 : !xls.array<2 x 3 x i32>
}
// -----

// CHECK-LABEL: array_tensor
func.func @array_tensor(%arg0: tensor<2xi32>, %arg1: tensor<2xi32>) -> !xls.array<2 x tensor<2xi32>> {
  // CHECK: xls.array
  %0 = xls.array %arg0, %arg1 : (tensor<2xi32>, tensor<2xi32>) -> !xls.array<2 x tensor<2xi32>>
  return %0 : !xls.array<2 x tensor<2xi32>>
}

// CHECK-LABEL: array_index
func.func @array_index(%arg0: !xls.array<4 x i8>, %arg1: i32) -> i8 {
  // CHECK: xls.array_index
  %0 = "xls.array_index"(%arg0, %arg1) : (!xls.array<4 x i8>, i32) -> i8
  return %0 : i8
}

// CHECK-LABEL: array_slice
func.func @array_slice(%arg0: !xls.array<4 x i8>, %arg1: i32) -> !xls.array<1 x i8> {
  // CHECK: xls.array_slice
  %0 = "xls.array_slice"(%arg0, %arg1) { width = 1 : i64 } : (!xls.array<4 x i8>, i32) -> !xls.array<1 x i8>
  return %0 : !xls.array<1 x i8>
}

// CHECK-LABEL: array_update
func.func @array_update(%arg0: !xls.array<4 x i8>, %arg1: i8, %arg2: i32) -> !xls.array<4 x i8> {
  // CHECK: xls.array_update
  %0 = "xls.array_update"(%arg0, %arg1, %arg2) : (!xls.array<4 x i8>, i8, i32) -> !xls.array<4 x i8>
  return %0 : !xls.array<4 x i8>
}

// CHECK-LABEL: array_update_tensor
func.func @array_update_tensor(%arg0: !xls.array<4 x tensor<3xi8>>, %arg1: tensor<3xi8>, %arg2: tensor<3xi32>) -> !xls.array<4 x tensor<3xi8>> {
  // CHECK: xls.array_update
  %0 = "xls.array_update"(%arg0, %arg1, %arg2) : (!xls.array<4 x tensor<3xi8>>, tensor<3xi8>, tensor<3xi32>) -> !xls.array<4 x tensor<3xi8>>
  return %0 : !xls.array<4 x tensor<3xi8>>
}

// CHECK-LABEL: constant_tensor
func.func @constant_tensor() -> tensor<3xi8> {
  // CHECK: xls.constant_tensor
  %0 = "xls.constant_tensor"() { value = dense<[0, 1, 2]> : tensor<3xi8> } : () -> tensor<3xi8>
  return %0 : tensor<3xi8>
}

// CHECK-LABEL: constant_scalar
func.func @constant_scalar() -> i7 {
  // CHECK: xls.constant_scalar
  %0 = "xls.constant_scalar"() { value = 6 : i7 } : () -> i7
  return %0 : i7
}

// CHECK-LABEL: literal
func.func @complex_literal() -> tuple<tuple<i1, i2, tuple<i32, i32>>, !xls.array<2 x i3>> {
  %lit = xls.literal : tuple<tuple<i1, i2, tuple<i32, i32>>, !xls.array<2 x i3>> {
    %0 = "xls.constant_scalar"() <{value = true}> : () -> i1
    %1 = "xls.constant_scalar"() <{value = -2 : i2}> : () -> i2
    %2 = "xls.constant_scalar"() <{value = 10 : i32}> : () -> i32
    %3 = "xls.constant_scalar"() <{value = 0 : i32}> : () -> i32
    %4 = "xls.tuple"(%2, %3) : (i32, i32) -> tuple<i32, i32>
    %5 = "xls.tuple"(%0, %1, %4) : (i1, i2, tuple<i32, i32>) -> tuple<i1, i2, tuple<i32, i32>>
    %6 = "xls.constant_scalar"() <{value = -4 : i3}> : () -> i3
    %7 = "xls.constant_scalar"() <{value = -3 : i3}> : () -> i3
    %8 = xls.array %6, %7 : (i3, i3) -> !xls.array<2 x i3>
    %final = "xls.tuple"(%5, %8) : (tuple<i1, i2, tuple<i32, i32>>, !xls.array<2 x i3>) -> tuple<tuple<i1, i2, tuple<i32, i32>>, !xls.array<2 x i3>>
    xls.yield %final : tuple<tuple<i1, i2, tuple<i32, i32>>, !xls.array<2 x i3>>
  }
  return %lit : tuple<tuple<i1, i2, tuple<i32, i32>>, !xls.array<2 x i3>>
}

// CHECK-LABEL: for
func.func @for(%arg0: i32, %arg1: i8, %arg2: i9) -> i32 {
  // CHECK: xls.for inits(%arg0) invariants(%arg1, %arg2) {
  // CHECK: } <trip_count = 6> : (i32, i8, i9) -> i32
  %0 = xls.for inits(%arg0) invariants(%arg1, %arg2) {
    ^bb0(%arg3: i32, %arg4: i32, %arg5: i8, %arg6: i9):
    xls.yield %arg3 : i32
  } <trip_count = 6> : (i32, i8, i9) -> i32
  return %0 : i32
}

func.func private @callee(%arg0: i8) -> i8

// CHECK-LABEL: vectorized_call
func.func @vectorized_call(%arg0: tensor<32xi8>) -> tensor<32xi8> {
  // CHECK: xls.vectorized_call
  %0 = xls.vectorized_call @callee(%arg0) : (tensor<32xi8>) -> tensor<32xi8>
  return %0 : tensor<32xi8>
}

xls.chan @mychan : i32
xls.chan @vector_chan : tensor<32xi32>

// CHECK-LABEL: xls.eproc @eproc(%arg0: i32) zeroinitializer attributes {min_pipeline_stages = 2 : i64}
xls.eproc @eproc(%arg: i32) zeroinitializer attributes {min_pipeline_stages = 2 : i64} {
  xls.yield %arg : i32
}

// CHECK: xls.instantiate_eproc @eproc ()
xls.instantiate_eproc @eproc ()

// CHECK: xls.instantiate_eproc @eproc as "different_name" (@mychan as @vector_chan)
xls.instantiate_eproc @eproc as "different_name" (@mychan as @vector_chan)

// CHECK-LABEL: func @blocking_receive
func.func @blocking_receive(%arg0: !xls.token, %arg1: i1) -> i32 {
  // CHECK: xls.blocking_receive %arg0, %arg1, @mychan : i32
  %tkn_out, %result = xls.blocking_receive %arg0, %arg1, @mychan : i32
  return %result : i32
}

// CHECK-LABEL: func @blocking_receive_nopred
func.func @blocking_receive_nopred(%arg0: !xls.token) -> i32 {
  // CHECK: xls.blocking_receive %arg0, @mychan : i32
  %tkn_out, %result = xls.blocking_receive %arg0, @mychan : i32
  return %result : i32
}

// CHECK-LABEL: func @nonblocking_receive
func.func @nonblocking_receive(%arg0: !xls.token) -> tensor<32xi32> {
  // CHECK: %tkn_out, %result, %valid = xls.nonblocking_receive %arg0, @vector_chan : tensor<32xi32>
  %tkn_out, %result, %valid = xls.nonblocking_receive %arg0, @vector_chan : tensor<32xi32>
  return %result : tensor<32xi32>
}

// CHECK-LABEL: func @send
func.func @send(%arg0: !xls.token, %arg1: i32, %arg2: i1) -> !xls.token {
  // CHECK: xls.send %arg0, %arg1, %arg2, @mychan : i32
  %result = xls.send %arg0, %arg1, %arg2, @mychan : i32
  return %result : !xls.token
}

// CHECK-LABEL: xls.sproc @sproc
xls.sproc @sproc() {
  spawns {
    %0, %1 = xls.schan<i32>("mychan")
    // CHECK: xls.spawn @mytarget(%in, %out) name_hint("name")
    xls.spawn @mytarget(%1, %0) name_hint("name") : !xls.schan<i32, in>, !xls.schan<i32, out>
    xls.yield
  }
  next (%state: i32) zeroinitializer {
    xls.yield %state : i32
  }
}

// CHECK-LABEL: xls.sproc @mytarget(%arg0: !xls.schan<i32, in>, %arg1: !xls.schan<i32, out>) attributes {min_pipeline_stages = 2 : i64} {
xls.sproc @mytarget(%chan: !xls.schan<i32, in>, %chan2: !xls.schan<i32, out>) attributes {min_pipeline_stages = 2 : i64} {
  spawns {
    xls.yield
  }
  next (%state: i1) zeroinitializer {
    xls.yield %state : i1
  }
}

// CHECK-LABEL: xls.sproc @sproc2() top {
xls.sproc @sproc2() top {
  spawns {
    %0, %1 = xls.schan<i32>("mychan")
    xls.yield %1 : !xls.schan<i32, in>
  }
  next (%chan: !xls.schan<i32, in>, %state: i32) zeroinitializer {
    %tok = xls.after_all : !xls.token
    %tok2, %result = xls.sblocking_receive %tok, %chan : (!xls.token, !xls.schan<i32, in>) -> (!xls.token, i32)
    xls.yield %state : i32
  }
}

// CHECK-LABEL: func @array_concat
func.func @array_concat(%arg0: !xls.array<2 x i32>, %arg1: !xls.array<2 x i32>) -> !xls.array<4 x i32> {
  // CHECK: xls.array_concat
  %0 = xls.array_concat %arg0, %arg1 : (!xls.array<2 x i32>, !xls.array<2 x i32>) -> !xls.array<4 x i32>
  return %0 : !xls.array<4 x i32>
}

// CHECK-LABEL: func @array_update_slice
func.func @array_update_slice(%arg0: !xls.array<4 x i32>, %arg1: !xls.array<2 x i32>, %arg2: i32, %arg3: i32) -> !xls.array<4 x i32> {
  // CHECK: xls.array_update_slice
  %0 = xls.array_update_slice %arg1 into %arg0[%arg2 +: 2] : !xls.array<4 x i32>
  return %0 : !xls.array<4 x i32>
}

// CHECK-LABEL: func @trace
func.func @trace(%arg0: i32, %tkn: !xls.token) -> !xls.token {
  // CHECK: xls.trace %arg1, "a {}"(%arg0) : i32 verbosity 1
  %0 = xls.trace %tkn, "a {}"(%arg0) : i32 verbosity 1
  return %0 : !xls.token
}

// CHECK-LABEL: func @trace_cond
func.func @trace_cond(%arg0: i32, %tkn: !xls.token, %cond: i1) -> !xls.token {
  // CHECK: xls.trace %arg1, %arg2, "a {}"
  %0 = xls.trace %tkn, %cond, "a {}"
  return %0 : !xls.token
}

// CHECK-LABEL: xls.instantiate_extern_eproc "external" ("arg0" as @c1, "result0" as @c2)
xls.chan @c1 : i32
xls.chan @c2 : i32
xls.instantiate_extern_eproc "external" ("arg0" as @c1, "result0" as @c2)

// CHECK-LABEL: xls.instantiate_extern_eproc "external" as "different_name" ("arg0" as @c1, "result0" as @c2)
xls.instantiate_extern_eproc "external" as "different_name" ("arg0" as @c1, "result0" as @c2)

// CHECK-LABEL: xls.extern_sproc @external_sproc (arg0: !xls.schan<i32, in>, result0: !xls.schan<i32, out>)
xls.extern_sproc @external_sproc (arg0: !xls.schan<i32, in>, result0: !xls.schan<i32, out>)

// CHECK-LABEL: xls.extern_sproc @private_external_sproc (arg0: !xls.schan<i32, in>) <sym_visibility = "private">
xls.extern_sproc @private_external_sproc (arg0: !xls.schan<i32, in>) <sym_visibility = "private">

// CHECK-LABEL: xls.import_dslx_file_package "foo.x" as @f32lib <sym_visibility = "private">
xls.import_dslx_file_package "foo.x" as @f32lib <sym_visibility = "private">

// CHECK-LABEL: xls.import_verilog_file "bar.v" as @vlib <sym_visibility = "private">
xls.import_verilog_file "bar.v" as @vlib <sym_visibility = "private">

// CHECK-LABEL: func @call_dslx_pure
func.func @call_dslx_pure(%arg0: i32) -> i32 {
  // CHECK: xls.call_dslx "foo.x" : "g"(%arg0) <is_pure> {some_attr = 1 : i64} : (i32) -> i32
  %0 = xls.call_dslx "foo.x" : "g"(%arg0) <is_pure> {some_attr = 1 : i64} : (i32) -> i32
  return %0 : i32
}

// CHECK-LABEL: xls.export_dslx @myfunc <@f32lib : "add">
xls.export_dslx @myfunc <@f32lib: "add">

// -----

// expected-error@+1 {{yielded state type does not match carried state type ('tuple<i7>' vs 'tuple<i32>'}}
xls.eproc @eproc(%arg: i32) zeroinitializer {
  %0 = "xls.constant_scalar"() { value = 6 : i7 } : () -> i7
  xls.yield %0 : i7
}

// -----

// expected-error@+1 {{op next expects 1 channels but spawns yields 0}}
xls.sproc @sproc() {
  spawns {
    xls.yield
  }
  next (%chan: !xls.schan<i32, in>, %state: i32) zeroinitializer {
    xls.yield %state : i32
  }
}

// -----

// expected-error@+1 {{op next expects channel of type '!xls.schan<i32, out>' but spawns yields channel of type '!xls.schan<i32, in>'}}
xls.sproc @sproc(%input: !xls.schan<i32, in>) {
  spawns {
    xls.yield %input : !xls.schan<i32, in>
  }
  next (%chan: !xls.schan<i32, out>, %state: i32) zeroinitializer {
    xls.yield %state : i32
  }
}

// -----

// expected-error@+1 {{op next expects 0 channels but spawns yields 1}}
xls.sproc @sproc(%input: !xls.schan<i32, in>) {
  spawns {
    xls.yield %input : !xls.schan<i32, in>
  }
  next (%state: i32) zeroinitializer {
    xls.yield %state : i32
  }
}

// -----

xls.sproc @sproc2() {
  spawns {
    %0, %1 = xls.schan<i32>("mychan")
    xls.yield %1 : !xls.schan<i32, in>
  }
  next (%chan: !xls.schan<i32, in>, %state: i32) zeroinitializer {
    %tok = xls.after_all : !xls.token
    %tok2, %result = xls.sblocking_receive %tok, %chan : (!xls.token, !xls.schan<i32, in>) -> (!xls.token, i32)
    // expected-error@+1 {{op channel is not an output channel}}
    %tok3 = xls.ssend %tok, %result, %chan : (!xls.token, i32, !xls.schan<i32, in>) -> !xls.token
    xls.yield %state : i32
  }
}

// -----

xls.eproc @eproc(%arg: i32) zeroinitializer {
  xls.yield %arg : i32
}

// expected-error@+1 {{'xls.instantiate_eproc' op '@unknown' does not reference a valid channel}}
xls.instantiate_eproc @eproc (@unknown as @unknown)


// -----

xls.eproc @eproc(%pred: i1, %arg: i32) zeroinitializer {
// CHECK-LABEL: xls.eproc @eproc(
// CHECK-SAME:   %[[VAL_0:.*]]: i1,
// CHECK-SAME:   %[[VAL_1:.*]]: i32
// CHECK: xls.next_value {{\[}}%[[VAL_0]], %[[VAL_1]]], {{\[}}%[[VAL_0]], %[[VAL_1]]] : (i32, i32) -> i32
  %0 = xls.next_value [%pred, %arg], [%pred, %arg] : (i32, i32) -> i32
  xls.yield %pred, %0 : i1, i32
}

// -----

// CHECK-LABEL: xls.block @simple_block
// CHECK-SAME: [clock: "clk"]
// CHECK-SAME: (%in: i32) -> (%out : i32)
// CHECK: xls.register @state : i32
// CHECK: xls.register_read @state : i32
// CHECK: xls.register_write @state
// CHECK: xls.block_output
xls.block @simple_block[clock: "clk"](%in : i32) -> (%out : i32) {
  xls.register @state : i32
  %q = xls.register_read @state : i32
  %sum = xls.add %in, %q : i32
  xls.register_write @state, %sum : i32
  xls.block_output %sum : i32
}

// -----

// CHECK-LABEL: xls.block @passthrough
// CHECK-SAME: (%x: i32) -> (%y : i32)
xls.block @passthrough(%x : i32) -> (%y : i32) {
  xls.block_output %x : i32
}

// -----

// CHECK-LABEL: xls.block @multi_port
// CHECK-SAME: [clock: "clk"]
// CHECK-SAME: (%a: i32, %b: i1) -> (%sum : i32, %flag : i1)
xls.block @multi_port[clock: "clk"](%a : i32, %b : i1) -> (%sum : i32, %flag : i1) {
  xls.block_output %a, %b : i32, i1
}

// -----

// CHECK-LABEL: xls.block @with_reset
// CHECK-SAME: [clock: "clk", reset: %rst]
// CHECK-SAME: (%in: i32) -> (%out : i32)
// CHECK: xls.register @r <reset_value = 0 : i32> : i32
xls.block @with_reset[clock: "clk", reset: %rst](%in : i32) -> (%out : i32) {
  xls.register @r <reset_value = 0 : i32> : i32
  %q = xls.register_read @r : i32
  xls.register_write @r, %in : i32
  xls.block_output %q : i32
}

// -----

// CHECK-LABEL: xls.block @register_write_with_le
// CHECK: xls.register_write @r, %in load_enable %le : i32
xls.block @register_write_with_le[clock: "clk"](%in : i32, %le : i1) -> (%out : i32) {
  xls.register @r : i32
  %q = xls.register_read @r : i32
  xls.register_write @r, %in load_enable %le : i32
  xls.block_output %q : i32
}

// -----

// CHECK-LABEL: xls.block @register_write_with_reset
// CHECK: xls.register_write @r, %in reset %rst : i32
xls.block @register_write_with_reset[clock: "clk", reset: %rst](%in : i32) -> (%out : i32) {
  xls.register @r <reset_value = 0 : i32> : i32
  %q = xls.register_read @r : i32
  xls.register_write @r, %in reset %rst : i32
  xls.block_output %q : i32
}

// -----

// CHECK-LABEL: xls.block @register_write_with_le_and_reset
// CHECK: xls.register_write @r, %in load_enable %le reset %rst : i32
xls.block @register_write_with_le_and_reset[clock: "clk", reset: %rst](%in : i32, %le : i1) -> (%out : i32) {
  xls.register @r <reset_value = 0 : i32> : i32
  %q = xls.register_read @r : i32
  xls.register_write @r, %in load_enable %le reset %rst : i32
  xls.block_output %q : i32
}

// -----

xls.block @reg_type_mismatch(%in : i32) -> (%out : i32) {
  xls.register @myreg : i32
  // expected-error@+1 {{register type does not match element type ('i32' vs 'i8')}}
  %val = xls.register_read @myreg : i8
  xls.block_output %in : i32
}

// -----

xls.block @reg_missing(%in : i32) -> (%out : i32) {
  // expected-error@+1 {{register symbol not found: @nonexistent}}
  %val = xls.register_read @nonexistent : i32
  xls.block_output %in : i32
}

// -----

// CHECK-LABEL: xls.block @child_for_inst
// CHECK-LABEL: xls.block @block_instantiate_test
// CHECK: xls.block_instantiate "inst" @child_for_inst(%in) : (i32) -> (i32)
xls.block @child_for_inst(%a : i32) -> (%out : i32) {
  xls.block_output %a : i32
}
xls.block @block_instantiate_test(%in : i32) -> (%out : i32) {
  %result = xls.block_instantiate "inst" @child_for_inst(%in) : (i32) -> (i32)
  xls.block_output %result : i32
}

// -----

// CHECK-LABEL: xls.block @child_multi
// CHECK-LABEL: xls.block @block_instantiate_multi
// CHECK: xls.block_instantiate "multi_inst" @child_multi(%a, %b) : (i32, i16) -> (i32, i16)
xls.block @child_multi(%x : i32, %y : i16) -> (%p : i32, %q : i16) {
  xls.block_output %x, %y : i32, i16
}
xls.block @block_instantiate_multi(%a : i32, %b : i16) -> (%r : i32, %s : i16) {
  %p, %q = xls.block_instantiate "multi_inst" @child_multi(%a, %b) : (i32, i16) -> (i32, i16)
  xls.block_output %p, %q : i32, i16
}

// -----

// Labels need not be valid SystemVerilog identifiers, only non-empty.
// CHECK-LABEL: func.func @assert_and_cover(
// CHECK-SAME:       %[[TKN:.*]]: !xls.token, %[[COND:.*]]: i1)
// CHECK:         %[[T1:.*]] = xls.assert %[[TKN]], %[[COND]], "msg"{{$}}
// CHECK:         %[[T2:.*]] = xls.assert %[[T1]], %[[COND]], "msg", "my assert"
// CHECK:         xls.cover %[[COND]]{{$}}
// CHECK:         xls.cover %[[COND]], "my cover"
// CHECK:         return %[[T2]]
func.func @assert_and_cover(%tkn: !xls.token, %cond: i1) -> !xls.token {
  %0 = xls.assert %tkn, %cond, "msg"
  %1 = xls.assert %0, %cond, "msg", "my assert"
  xls.cover %cond
  xls.cover %cond, "my cover"
  return %1 : !xls.token
}

// -----

func.func @assert_empty_label(%tkn: !xls.token, %cond: i1) -> !xls.token {
  // expected-error@+1 {{'xls.assert' op label must not be empty}}
  %0 = xls.assert %tkn, %cond, "msg", ""
  return %0 : !xls.token
}

// -----

func.func @cover_empty_label(%cond: i1) {
  // expected-error@+1 {{'xls.cover' op label must not be empty; omit it instead}}
  xls.cover %cond, ""
  return
}
