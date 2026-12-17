# Copyright 2020 The XLS Authors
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

"""Tests for DSLX modules with various forms of errors."""

import os
import re
import subprocess as subp
import textwrap
from typing import Optional, Set

from absl import logging

from absl.testing import parameterized
from xls.common import runfiles
from xls.common import test_base

_INTERP_PATH = runfiles.get_path('xls/dslx/interpreter_main')


class ImportModuleWithTypeErrorTest(parameterized.TestCase):

  def _run(
      self,
      path: str,
      warnings_as_errors: bool = True,
      want_err_retcode: bool = True,
      alsologtostderr: bool = False,
      *,
      compare: Optional[
          str
      ] = 'jit',  # default on comparing to catch IR onversion and JIT errors.
      enable_warnings: Optional[Set[str]] = None,
  ) -> str:
    cmd = [
        _INTERP_PATH,
        path,
        f'--warnings_as_errors={str(warnings_as_errors).lower()}',
    ]

    if compare:
      cmd.append('--compare=' + compare)

    if enable_warnings:
      cmd.append('--enable_warnings=' + ','.join(sorted(enable_warnings)))

    if alsologtostderr:
      cmd.append('--alsologtostderr')

    # The environment variable TESTBRIDGE_TEST_ONLY coming from this test itself
    # interferes with interpreter_main from running in-file tests (those with
    # `#[test]` attribute, so we need to use a new env here.
    env = dict(os.environ)
    env.pop('TESTBRIDGE_TEST_ONLY', '')
    logging.info('running: %s', subp.list2cmdline(cmd))
    p = subp.run(cmd, stderr=subp.PIPE, check=False, encoding='utf-8', env=env)
    logging.info('stderr: %r', p.stderr)

    # Check that there is no RET_CHECK output in stderr.
    self.assertNotIn('RET_CHECK', p.stderr)

    if want_err_retcode:
      self.assertNotEqual(p.returncode, 0)
    else:
      self.assertEqual(p.returncode, 0)
    return p.stderr

  def _test_simple(
      self,
      contents: str,
      want_type: str,
      want_message_substr: str,
  ):
    tmp = self.create_tempfile(content=contents)
    stderr = self._run(tmp.full_path)
    self.assertIn(want_type, stderr)
    self.assertIn(want_message_substr, stderr)

  def _assert_type_mismatch(self, type1: str, type2: str, error_message: str):
    self.assertRegex(
        error_message,
        'TypeInferenceError: type mismatch: '
        + re.escape(type1)
        + ' vs\\. '
        + re.escape(type2),
    )

  def _assert_size_mismatch(self, type1: str, type2: str, error_message: str):
    self.assertRegex(
        error_message,
        'TypeInferenceError: size mismatch: '
        + re.escape(type1)
        + ' vs\\. '
        + re.escape(type2),
    )

  def _assert_sign_mismatch(self, type1: str, type2: str, error_message: str):
    self.assertRegex(
        error_message,
        'TypeInferenceError: signed vs\\. unsigned mismatch: '
        + re.escape(type1)
        + ' vs\\. '
        + re.escape(type2),
    )

  def _assert_cannot_cast_type(
      self, type1: str, type2: str, error_message: str
  ):
    self.assertRegex(
        error_message,
        'Cannot cast from (expression )?type `?'
        + re.escape(type1)
        + '`? to [^`]*`?'
        + re.escape(type2),
    )

  def test_failing_test_output(self):
    stderr = self._run(
        'xls/dslx/tests/errors/two_failing_tests.x',
    )
    lines = [line for line in stderr.splitlines() if line.startswith('[')]
    self.assertLen(lines, 9)
    self.assertEqual(lines[0], '[ RUN UNITTEST  ] first_failing')
    self.assertEqual(lines[1], '[        FAILED ] first_failing')
    self.assertEqual(lines[2], '[ RUN UNITTEST  ] second_failing')
    self.assertEqual(lines[3], '[        FAILED ] second_failing')
    self.assertEqual(
        lines[4], '[===============] 2 test(s) ran; 2 failed; 0 skipped.'
    )
    self.assertRegex(lines[5], r'\[ SEED [\d ]{16} \]')
    self.assertEqual(
        lines[6],
        '[ RUN QUICKCHECK        ] always_false cases: test_count=default=1000',
    )
    self.assertEqual(lines[7], '[                FAILED ] always_false')
    self.assertEqual(lines[8], '[=======================] 1 quickcheck(s) ran.')

  def test_imports_module_with_type_error(self):
    stderr = self._run(
        'xls/dslx/tests/errors/imports_has_type_error.x',
    )
    self._assert_size_mismatch('u32', 'u8', stderr)

  def test_imports_and_causes_ref_error(self):
    stderr = self._run(
        'xls/dslx/tests/errors/imports_and_causes_ref_error.x',
    )
    self.assertIn('TypeInferenceError', stderr)
    self.assertIn(
        'xls/dslx/tests/errors/imports_and_causes_ref_error.x:17:17-17:43',
        stderr,
    )

  def test_imports_private_enum(self):
    stderr = self._run(
        'xls/dslx/tests/errors/imports_private_enum.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/imports_private_enum.x:17:14-17:40',
        stderr,
    )

  def test_imports_dne(self):
    stderr = self._run(
        'xls/dslx/tests/errors/imports_and_typedefs_dne_type.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/imports_and_typedefs_dne_type.x:17:12-17:48',
        stderr,
    )
    self.assertIn(
        'Attempted to refer to a module member'
        " mod_private_enum::ReallyDoesNotExist that doesn't exist",
        stderr,
    )

  def test_colon_ref_builtin(self):
    stderr = self._run(
        'xls/dslx/tests/errors/colon_ref_builtin.x',
    )
    self.assertIn('String is not a BuiltinType: "update"', stderr)

  def test_constant_without_type_annotation(self):
    stderr = self._run(
        'xls/dslx/tests/errors/constant_without_type_annot.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/constant_without_type_annot.x:15:13-15:15',
        stderr,
    )
    self.assertIn(
        'must have a type annotation on at least one side of its assignment',
        stderr,
    )

  def test_duplicate_top_name(self):
    stderr = self._run(
        'xls/dslx/tests/errors/duplicate_top_name.x',
    )
    self.assertIn('already contains a member named `xType`', stderr)
    self.assertIn(
        'xls/dslx/tests/errors/duplicate_top_name.x:16:1-16:17',
        stderr,
    )

  def test_bad_annotation(self):
    stderr = self._run(
        'xls/dslx/tests/errors/bad_annotation.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/bad_annotation.x:15:11-15:12', stderr
    )
    self.assertIn("identifier 'x' doesn't resolve to a type", stderr)

  def test_invalid_colon_ref_as_literal_type(self):
    test_path = (
        'xls/dslx/tests/errors/invalid_colon_ref_as_literal_type.x'
    )
    stderr = self._run(test_path)
    self._assert_type_mismatch('ModStruct', 'u8', stderr)

  def test_invalid_parameter_cast(self):
    stderr = self._run(
        'xls/dslx/tests/errors/invalid_parameter_cast.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/invalid_parameter_cast.x:16:7-16:10',
        stderr,
    )
    self.assertIn(
        'Old-style cast only permitted for constant arrays/tuples and literal'
        ' numbers',
        stderr,
    )

  def test_multiple_mod_level_const_bindings(self):
    stderr = self._run(
        'xls/dslx/tests/errors/multiple_mod_level_const_bindings.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/multiple_mod_level_const_bindings.x:16:7-16:10',
        stderr,
    )
    self.assertIn(
        'Constant definition is shadowing an existing definition', stderr
    )

  def test_double_define_top_level_function(self):
    stderr = self._run(
        'xls/dslx/tests/errors/double_define_top_level_function.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/double_define_top_level_function.x:18:4-18:7',
        stderr,
    )
    self.assertIn('defined in this module multiple times', stderr)

  def test_double_define_test_function(self):
    stderr = self._run(
        'xls/dslx/tests/errors/double_define_test_function.x',
    )
    # This is the test function we collide with.
    self.assertIn(
        'xls/dslx/tests/errors/double_define_test_function.x:19:1-22:2',
        stderr,
    )
    self.assertIn(
        "Function 'add_test' is defined in this module multiple times", stderr
    )

  def test_bad_dim(self):
    stderr = self._run(
        'xls/dslx/tests/errors/bad_dim.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/bad_dim.x:15:16-15:17', stderr
    )
    self.assertIn('Expected start of an expression; got: +', stderr)

  def test_match_multi_pattern_with_bindings(self):
    stderr = self._run(
        'xls/dslx/tests/errors/match_multi_pattern_with_bindings.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/match_multi_pattern_with_bindings.x:17:5-17:7',
        stderr,
    )
    self.assertIn(
        'Cannot bind names in a match arm with multiple patterns', stderr
    )

  def test_co_recursion(self):
    stderr = self._run(
        'xls/dslx/tests/errors/co_recursion.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/co_recursion.x:17:3-17:6', stderr
    )
    self.assertIn('Cannot find a definition for name: "bar"', stderr)

  def test_self_recursion(self):
    stderr = self._run(
        'xls/dslx/tests/errors/self_recursion.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/self_recursion.x:17:33-17:44', stderr
    )
    self.assertIn('Recursion of function `regular_recursion` detected', stderr)

  def test_tail_call(self):
    stderr = self._run(
        'xls/dslx/tests/errors/tail_call.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/tail_call.x:16:35-16:44', stderr
    )
    self.assertIn('Recursion of function `f` detected', stderr)

  @parameterized.named_parameters(
      dict(
          testcase_name='unknown_field',
          pattern='S { opcod: value, .. }',
          span='3:13-3:18',
          message='Struct `S` has no field `opcod`',
      ),
      dict(
          testcase_name='missing_field',
          pattern='S { opcode }',
          span='3:9-3:21',
          message=(
              'Pattern for struct `S` is missing field `valid`.'
              ' Use `..` to ignore remaining fields.'
          ),
      ),
      dict(
          testcase_name='nonfinal_rest',
          pattern='S { .., opcode }',
          span='3:13-3:15',
          message='`..` must be the last item in a struct pattern.',
      ),
      dict(
          testcase_name='non_struct',
          pattern='u8 { .. }',
          span='3:9-3:11',
          message='Expected a struct type in let pattern; got `u8`.',
      ),
  )
  def test_struct_let_pattern(self, pattern: str, span: str, message: str):
    program = textwrap.dedent("""\
        struct S { opcode: u8, valid: bool }
        fn f(s: S) {
            let %s = s;
        }
        """) % pattern
    tmp = self.create_tempfile(content=program)
    stderr = self._run(tmp.full_path)
    self.assertIn(f'{tmp.full_path}:{span}\n', stderr)
    self.assertIn(message, stderr)

  def test_struct_let_pattern_duplicate_field(self):
    program = textwrap.dedent("""\
        struct S { opcode: u8 }
        fn f(s: S) {
            let S {
                opcode,
                opcode: _,
            } = s;
        }
        """)
    tmp = self.create_tempfile(content=program)
    stderr = self._run(tmp.full_path)

    msg = 'Duplicate field `opcode` in struct pattern; first specified at 4:9.'
    duplicate = textwrap.dedent(f"""\
        0005:         opcode: _,
        ~~~~~~~~~~~~~~^----^ ParseError: {msg}
        """)
    original = textwrap.dedent("""\
        0004:         opcode,
        ~~~~~~~~~~~~~~^----^
        """)
    self.assertIn(f'{tmp.full_path}:5:9-5:15\n', stderr)
    self.assertIn(duplicate, stderr)
    self.assertIn(f'{tmp.full_path}:4:9-4:15\n', stderr)
    self.assertIn(original, stderr)

  def test_let_destructure_same_name(self):
    stderr = self._run(
        'xls/dslx/tests/errors/let_destructure_same_name.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/let_destructure_same_name.x:17:11-17:12',
        stderr,
    )
    self.assertIn("Name 'i' is defined twice in this pattern", stderr)

  def test_empty_array_error(self):
    stderr = self._run(
        'xls/dslx/tests/errors/empty_array.x',
    )
    self.assertIn(
        'Attempting to concretize `Any` type',
        stderr,
    )

  def test_invalid_array_expression_type(self):
    stderr = self._run(
        'xls/dslx/tests/errors/invalid_array_expression_type.x',
    )
    self._assert_size_mismatch('u8', 'u32', stderr)

  def test_invalid_array_expression_size(self):
    stderr = self._run(
        'xls/dslx/tests/errors/invalid_array_expression_size.x',
    )
    self.assertIn(
        'xls/dslx/tests/errors/invalid_array_expression_size.x:16:20-16:36',
        stderr,
    )
    self._assert_type_mismatch('u32[1]', 'u32[2]', stderr)

  def test_double_define_parameter(self):
    stderr = self._run(
        'xls/dslx/tests/errors/double_define_parameter.x',
    )
    self.assertIn(
        'ParseError: Name `x` is defined more than once in parameter list',
        stderr,
    )

  def test_non_constexpr_slice(self):
    stderr = self._run(
        'xls/dslx/tests/errors/non_constexpr_slice.x',
    )
    self.assertIn(
        'expr `x` is not constexpr',
        stderr,
    )

  def test_scan_error_pretty_printed(self):
    stderr = self._run(
        'xls/dslx/tests/errors/no_radix.x',
    )
    self.assertIn(
        '^ ScanError: Invalid radix for number, '
        + 'expect 0b or 0x because of leading 0.',
        stderr,
    )

  def test_negative_shift_amount_shl(self):
    stderr = self._run(
        'xls/dslx/tests/errors/negative_shift_amount_shl.x',
    )
    self.assertIn(
        'Shift amount must be unsigned',
        stderr,
    )

  def test_negative_shift_amount_shr(self):
    stderr = self._run(
        'xls/dslx/tests/errors/negative_shift_amount_shr.x',
    )
    self.assertIn(
        'Shift amount must be unsigned',
        stderr,
    )

  def test_over_shift(self):
    stderr = self._run(
        'xls/dslx/tests/errors/over_shift_amount.x',
    )
    self.assertIn(
        'Shifting a 4-bit value (`uN[4]`) by a constexpr shift of 5 exceeds its'
        ' bit width.',
        stderr,
    )

  def test_colon_ref_of_type_alias(self):
    stderr = self._run(
        'xls/dslx/tests/errors/colon_ref_of_type_alias.x',
    )
    self.assertIn(
        "'one' is not defined by the impl for struct 'APFloat'.",
        stderr,
    )

  def test_cast_bits_to_struct_array(self):
    stderr = self._run(
        'xls/dslx/tests/errors/cast_bits_to_struct_array.x',
    )
    self._assert_cannot_cast_type('uN[64]', 'S { member: uN[32] }[2]', stderr)

  def test_cast_int_to_struct(self):
    stderr = self._run(
        'xls/dslx/tests/errors/cast_int_to_struct.x',
    )
    self._assert_cannot_cast_type('uN[32]', 'S', stderr)

  def test_cast_struct_to_int(self):
    stderr = self._run(
        'xls/dslx/tests/errors/cast_struct_to_int.x',
    )
    s = 'S { member: uN[32] }'
    self._assert_cannot_cast_type(s, 'uN[32]', stderr)

  def test_cast_struct_array_to_bits(self):
    stderr = self._run(
        'xls/dslx/tests/errors/cast_struct_array_to_bits.x',
    )
    self._assert_cannot_cast_type('S { member: uN[32] }[2]', 'uN[64]', stderr)

  def test_destructure_fallible(self):
    stderr = self._run(
        'xls/dslx/tests/errors/destructure_fallible.x',
        # Intentional defined-but-not-used.
        warnings_as_errors=False,
    )
    self.assertIn(
        'FailureError: The program being interpreted failed! (u8:0, u8:0)',
        stderr,
    )

  def test_match_not_exhaustive(self):
    stderr = self._run(
        'xls/dslx/tests/errors/match_not_exhaustive.x',
    )
    self.assertIn('match_not_exhaustive.x:16:5-19:6', stderr)
    self.assertIn('Match patterns are not exhaustive', stderr)

  def test_bad_coverpoint_name(self):
    stderr = self._run(
        'xls/dslx/tests/errors/coverpoint_bad_name.x',
    )
    self.assertIn('coverpoint_bad_name.x:16:9-16:40', stderr)
    self.assertIn('A coverpoint identifier must start with', stderr)

  def test_arg0_type_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/arg0_type_mismatch.x',
    )
    self._assert_size_mismatch('u2', 'u32', stderr)

  def test_arg1_type_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/arg1_type_mismatch.x',
    )
    self._assert_size_mismatch('u3', 'u32', stderr)

  def test_num_args_type_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/num_args_type_mismatch.x',
    )
    self.assertIn('ArgCountMismatchError', stderr)
    self.assertIn('Expected 3', stderr)
    self.assertIn('got 2', stderr)

  def test_index_struct_value(self):
    stderr = self._run(
        'xls/dslx/tests/errors/index_struct_value.x',
    )
    self._assert_type_mismatch('S', 'u32', stderr)

  def test_non_const_array_type_dimension(self):
    stderr = self._run(
        'xls/dslx/tests/errors/non_const_array_type_dimension.x',
    )
    self.assertIn('non_const_array_type_dimension.x:16:7-16:8', stderr)
    self.assertIn('expr `x` is not constexpr', stderr)

  def test_array_type_dimension_with_width_annotated(self):
    stderr = self._run(
        'xls/dslx/tests/errors/array_type_dimension_with_width_annotated.x',
    )
    self.assertIn(
        'array_type_dimension_with_width_annotated.x:15:24-15:28', stderr
    )
    self._assert_size_mismatch('u8', 'u32', stderr)

  def test_signed_array_size(self):
    stderr = self._run(
        'xls/dslx/tests/errors/signed_array_size.x',
    )
    self.assertIn('signed_array_size.x:17:18-17:22', stderr)
    self._assert_sign_mismatch('s32', 'u32', stderr)

  # TODO(leary): 2021-06-30 We currently don't flag when an array dimension
  # value resolves to signed *after* parametric instantiation.
  @test_base.skip('Currently not flagging this as an error')
  def test_signed_parametric_in_array_size(self):
    self._run(
        'xls/dslx/tests/errors/signed_parametric_in_array_size.x',
    )

  def test_duplicate_match_arm(self):
    stderr = self._run(
        'xls/dslx/tests/errors/duplicate_match_arm.x',
    )
    self.assertIn('duplicate_match_arm.x:22:5-22:8', stderr)
    self.assertIn('Exact-duplicate pattern match detected `FOO`', stderr)

  def test_duplicate_enum_match_arm(self):
    stderr = self._run(
        'xls/dslx/tests/errors/duplicate_enum_match_arm.x',
    )
    self.assertIn('duplicate_enum_match_arm.x:19:5-19:15', stderr)
    self.assertIn('duplicate_enum_match_arm.x:20:18-20:28', stderr)
    self.assertIn('Exact-duplicate pattern match detected `Example::A`', stderr)
    self.assertIn(
        'previously @'
        ' xls/dslx/tests/errors/duplicate_enum_match_arm.x:19:5-19:15',
        stderr,
    )

  def test_trace_fmt_empty_err(self):
    stderr = self._run(
        'xls/dslx/tests/errors/trace_fmt_empty.x',
    )
    self.assertIn('trace_fmt_empty.x:16:13-16:15', stderr)
    self.assertIn('trace_fmt! macro must have at least 1 argument.', stderr)

  def test_trace_fmt_not_string(self):
    stderr = self._run(
        'xls/dslx/tests/errors/trace_fmt_not_string.x',
    )
    self.assertIn('trace_fmt_not_string.x:16:13-16:16', stderr)
    self.assertIn(
        'Expected a literal format string; got `5`',
        stderr,
    )

  def test_trace_fmt_bad_string(self):
    stderr = self._run(
        'xls/dslx/tests/errors/trace_fmt_bad_string.x',
    )
    self.assertIn('trace_fmt_bad_string.x:16:14-16:22', stderr)
    self.assertIn('{ without matching }', stderr)

  def test_trace_fmt_no_parametrics(self):
    stderr = self._run(
        'xls/dslx/tests/errors/trace_fmt_no_parametrics.x',
    )
    self.assertIn('trace_fmt_no_parametrics.x:16:13-16:44', stderr)
    self.assertIn('does not expect parametric arguments', stderr)

  def test_trace_fmt_arg_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/trace_fmt_arg_mismatch.x',
    )
    self.assertIn('trace_fmt_arg_mismatch.x:16:13-16:32', stderr)
    self.assertIn('ArgCountMismatchError', stderr)
    self.assertIn(
        'expects 1 argument(s) from format but has 0 argument(s)', stderr
    )

  def test_vtrace_fmt_empty_err(self):
    stderr = self._run(
        'xls/dslx/tests/errors/vtrace_fmt_empty.x',
    )
    self.assertIn('vtrace_fmt_empty.x:16:14-16:16', stderr)
    self.assertIn('vtrace_fmt! macro must have at least 2 arguments.', stderr)

  def test_vtrace_fmt_one_arg_err(self):
    stderr = self._run(
        'xls/dslx/tests/errors/vtrace_fmt_one_arg.x',
    )
    self.assertIn('vtrace_fmt_one_arg.x:16:14-16:21', stderr)
    self.assertIn('vtrace_fmt! macro must have at least 2 arguments.', stderr)

  def test_vtrace_fmt_non_constexpr_verbosity(self):
    stderr = self._run(
        'xls/dslx/tests/errors/vtrace_fmt_non_constexpr_verbosity.x',
    )
    self.assertIn('vtrace_fmt_non_constexpr_verbosity.x:16:15-16:24', stderr)
    self.assertIn(
        'vtrace_fmt! verbosity values must be compile-time constants; got'
        ' `verbosity`',
        stderr,
    )

  def test_vtrace_fmt_non_integer_verbosity(self):
    stderr = self._run(
        'xls/dslx/tests/errors/vtrace_fmt_non_integer_verbosity.x',
    )
    self.assertIn('vtrace_fmt_non_integer_verbosity.x:16:15-16:22', stderr)
    self.assertIn(
        'vtrace_fmt! verbosity values must be positive integers; got `"Hello"`',
        stderr,
    )

  def test_vtrace_fmt_bad_string(self):
    stderr = self._run(
        'xls/dslx/tests/errors/vtrace_fmt_bad_string.x',
    )
    self.assertIn('vtrace_fmt_bad_string.x:16:22-16:30', stderr)
    self.assertIn('{ without matching }', stderr)

  def test_vtrace_fmt_no_parametrics(self):
    stderr = self._run(
        'xls/dslx/tests/errors/vtrace_fmt_no_parametrics.x',
    )
    self.assertIn('vtrace_fmt_no_parametrics.x:16:14-16:52', stderr)
    self.assertIn('does not expect parametric arguments', stderr)

  def test_vtrace_fmt_arg_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/vtrace_fmt_arg_mismatch.x',
    )
    self.assertIn('vtrace_fmt_arg_mismatch.x:16:14-16:40', stderr)
    self.assertIn('ArgCountMismatchError', stderr)
    self.assertIn(
        'expects 1 argument(s) from format but has 0 argument(s)', stderr
    )

  def test_oob_signed_value(self):
    stderr = self._run(
        'xls/dslx/tests/errors/oob_signed_value.x',
    )
    self.assertIn('oob_signed_value.x:16:3-16:9', stderr)
    self.assertIn('TypeInferenceError', stderr)
    self.assertIn("Value '128' does not fit in the bitwidth of a sN[8]", stderr)
    self.assertIn('Valid values are [-128, 127]', stderr)

  def test_oob_unigned_value(self):
    stderr = self._run(
        'xls/dslx/tests/errors/oob_unsigned_value.x',
    )
    self.assertIn('oob_unsigned_value.x:16:3-16:9', stderr)
    self.assertIn('TypeInferenceError', stderr)
    self.assertIn("Value '256' does not fit in the bitwidth of a uN[8]", stderr)
    self.assertIn('Valid values are [0, 255]', stderr)

  def test_useless_expression_statement_warning(self):
    stderr = self._run(
        'xls/dslx/tests/errors/useless_expression_statement.x',
        warnings_as_errors=False,
        want_err_retcode=False,
    )
    self.assertIn('useless_expression_statement.x:19:5-19:16', stderr)
    self.assertIn(
        'Expression statement `bar || abcd` appears useless (i.e. has no'
        ' side-effects)',
        stderr,
    )

    self._run(
        'xls/dslx/tests/errors/useless_expression_statement.x',
        warnings_as_errors=True,
        want_err_retcode=True,
    )

  def test_should_not_splat_warning(self):
    stderr = self._run(
        'xls/dslx/tests/errors/should_not_splat_warning.x',
        warnings_as_errors=False,
        want_err_retcode=False,
    )
    self.assertIn('should_not_splat_warning.x:18:31-18:32', stderr)
    self.assertIn(
        "'Splatted' struct instance has all members of struct defined, consider"
        ' removing the `..p`',
        stderr,
    )

    self._run(
        'xls/dslx/tests/errors/should_not_splat_warning.x',
        warnings_as_errors=True,
        want_err_retcode=True,
    )

  def test_trailing_comma_warning(self):
    stderr = self._run(
        'xls/dslx/tests/errors/trailing_comma_warning.x',
        warnings_as_errors=False,
        want_err_retcode=False,
    )
    self.assertIn('trailing_comma_warning.x:16:5-16:22', stderr)
    self.assertIn(
        (
            'Tuple expression (with >1 element) is on a single line, but has a'
            ' trailing comma.'
        ),
        stderr,
    )

    self._run(
        'xls/dslx/tests/errors/trailing_comma_warning.x',
        warnings_as_errors=True,
        want_err_retcode=True,
    )

  def test_missing_annotation_warning(self):
    stderr = self._run(
        'xls/dslx/tests/errors/missing_test_annotation_warning.x',
        warnings_as_errors=False,
        want_err_retcode=False,
    )
    self.assertIn('missing_test_annotation_warning.x:19:1-27:2', stderr)
    self.assertIn(
        (
            'Function `two_plus_two_test` ends with `_test` but is not marked'
            ' as a unit test via #[test]'
        ),
        stderr,
    )

    self._run(
        'xls/dslx/tests/errors/trailing_comma_warning.x',
        warnings_as_errors=True,
        want_err_retcode=True,
    )

  def test_unterminated_proc(self):
    stderr = self._run(
        'xls/dslx/tests/errors/unterminated_proc.x',
    )
    self.assertIn('unterminated_proc.x:23:1-23:1', stderr)
    self.assertIn('ParseError', stderr)
    self.assertIn('Unexpected token in proc body: EOF; want one of', stderr)

  def test_recursive_replicate(self):
    stderr = self._run(
        'xls/dslx/tests/errors/replicate_github_issue_263.x',
    )
    self.assertIn('replicate_github_issue_263.x:22:24-22:41', stderr)
    self.assertIn('TypeInferenceError', stderr)
    self.assertIn(
        'Recursion of function `replicate` detected -- recursion is currently'
        ' unsupported.',
        stderr,
    )

  def test_precise_struct_error(self):
    stderr = self._run(
        'xls/dslx/tests/errors/precise_struct_error.x',
        warnings_as_errors=False,
        want_err_retcode=True,
    )
    self.assertIn('precise_struct_error.x:19:6-19:14', stderr)
    self.assertIn('ParseError', stderr)
    self.assertIn('Cannot find a definition for name: "blahblah"', stderr)

  def test_zero_macro_on_enum_sans_zero(self):
    stderr = self._run(
        'xls/dslx/tests/errors/zero_macro_on_enum_sans_zero.x',
    )
    self.assertIn('zero_macro_on_enum_sans_zero.x:20:8-20:21', stderr)
    self.assertIn('TypeInferenceError', stderr)
    self.assertIn(
        "Enum type 'HasNoZero' does not have a known zero value.", stderr
    )

  def test_simple_zero_macro_misuses(self):
    def test(
        contents: str,
        want_message_substr: str,
        want_type: str = 'ParseError',
    ):
      self._test_simple(
          contents,
          want_type,
          want_message_substr,
      )

    test(
        'fn f(x: u32) -> u32 { zero!<u32>(x) }',
        'zero! macro does not take any arguments',
    )
    test('fn f() -> u32 { zero!<u32, u64>() }', 'got 2 parametric arguments')
    test('fn f() -> () { zero!<>() }', 'got 0 parametric arguments')
    test(
        'fn f() -> token { zero!<token>() }',
        'Cannot make a zero-value of token type',
        'TypeInferenceError',
    )
    test(
        'fn unit() -> () { () } fn f() { zero!<unit>() }',
        'Expected a type argument in `zero!<unit>()`; saw `unit`',
        'TypeInferenceError',
    )

  def test_all_ones_macro_on_enum_sans_all_ones_value(self):
    stderr = self._run(
        'xls/dslx/tests/errors/all_ones_macro_on_enum_sans_all_ones_value.x',
    )
    self.assertIn(
        'all_ones_macro_on_enum_sans_all_ones_value.x:22:12-22:33', stderr
    )
    self.assertIn('TypeInferenceError', stderr)
    self.assertIn(
        "Enum type 'HasNoAllOnesValue' does not have a known all-ones value.",
        stderr,
    )

  def test_simple_all_ones_macro_misuses(self):
    def test(
        contents: str,
        want_message_substr: str,
        want_type: str = 'ParseError',
    ):
      self._test_simple(
          contents,
          want_type,
          want_message_substr,
      )

    test(
        'fn f(x: u32) -> u32 { all_ones!<u32>(x) }',
        'all_ones! macro does not take any arguments',
    )
    test(
        'fn f() -> u32 { all_ones!<u32, u64>() }', 'got 2 parametric arguments'
    )
    test('fn f() -> () { all_ones!<>() }', 'got 0 parametric arguments')
    test(
        'fn f() -> token { all_ones!<token>() }',
        'Cannot make a all-ones-value of token type',
        'TypeInferenceError',
    )
    test(
        'fn unit() -> () { () } fn f() { all_ones!<unit>() }',
        'Expected a type argument in `all_ones!<unit>()`; saw `unit`',
        'TypeInferenceError',
    )

  def test_parametric_instantiation_with_runtime_value(self):
    stderr = self._run(
        'xls/dslx/tests/errors/parametric_instantiation_with_runtime_value.x',
    )
    self.assertIn(
        'parametric_instantiation_with_runtime_value.x:20:5-20:6', stderr
    )
    self.assertIn(
        'expr `x` is not constexpr',
        stderr,
    )

  def test_recursive_self_importer(self):
    stderr = self._run(
        'xls/dslx/tests/errors/recursive_self_importer.x',
    )
    # Filenames (& import names) are different lengths internally vs externally.
    self.assertRegex(stderr, r'recursive_self_importer.x:15:1-15:(54|74)')
    self.assertIn('RecursiveImportError', stderr)

  def test_corecursive_importer_a(self):
    stderr = self._run(
        'xls/dslx/tests/errors/corecursive_importer_a.x',
    )
    print(stderr)
    self.assertIn('RecursiveImportError', stderr)
    self.assertRegex(
        stderr,
        (
            r'previous import @'
            r' xls/dslx/tests/errors/corecursive_importer_a.x'
            r' \(entry\)'
        ),
    )
    self.assertRegex(
        stderr,
        (
            r'subsequent \(nested\) import @'
            # Filenames (& import names) are different lengths internally vs
            # externally.
            r' xls/dslx/tests/errors/corecursive_importer_b.x:15:1-15:(53|73)'
        ),
    )
    self.assertRegex(
        stderr,
        re.compile(
            r"""cycle:
    xls/dslx/tests/errors/corecursive_importer_a.x imports
    xls/dslx/tests/errors/corecursive_importer_b.x imports
    xls/dslx/tests/errors/corecursive_importer_a.x""",
            re.MULTILINE,
        ),
    )

  def test_imports_corecursive_importer(self):
    stderr = self._run(
        'xls/dslx/tests/errors/imports_corecursive_importer.x',
    )
    self.assertIn('RecursiveImportError', stderr)
    self.assertRegex(
        stderr,
        (
            r'previous import @'
            # Filenames (& import names) are different lengths internally vs
            # externally.
            r' xls/dslx/tests/errors/imports_corecursive_'
            r'importer.x:15:1-15:(53|73)'
        ),
    )
    self.assertRegex(
        stderr,
        (
            r'subsequent \(nested\) import @'
            # Filenames (& import names) are different lengths internally vs
            # externally.
            r' xls/dslx/tests/errors/corecursive_importer_b.x:15:1-15:(53|73)'
        ),
    )
    self.assertRegex(
        stderr,
        re.compile(
            r"""cycle:
    xls/dslx/tests/errors/corecursive_importer_a.x imports
    xls/dslx/tests/errors/corecursive_importer_b.x imports
    xls/dslx/tests/errors/corecursive_importer_a.x""",
            re.MULTILINE,
        ),
    )

  def test_equals_rhs_undefined_nameref(self):
    stderr = self._run(
        'xls/dslx/tests/errors/equals_rhs_undefined_nameref.x',
    )
    self.assertIn('equals_rhs_undefined_nameref.x:16:13-16:14', stderr)
    self.assertIn('ParseError: Cannot find a definition for name: "x"', stderr)

  def test_umin_type_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/umin_type_mismatch.x',
    )
    self.assertIn('umin_type_mismatch.x:21:5-21:13', stderr)
    self._assert_size_mismatch('xN[bool:0][42]', 'u32', stderr)

  def test_diag_block_with_trailing_semi(self):
    stderr = self._run(
        'xls/dslx/tests/errors/add_to_name_from_trailing_semi_block.x',
    )
    self._assert_type_mismatch('()', 'u32', stderr)

  def test_proc_recv_if_reversed(self):
    """Tests a proc with recv_if with reversed arguments."""
    stderr = self._run(
        'xls/dslx/tests/errors/proc_recv_if_reversed.x',
    )
    self._assert_type_mismatch('bool', 'chan<Any>', stderr)

  def test_spawn_wrong_argc(self):
    stderr = self._run(
        'xls/dslx/tests/errors/spawn_wrong_argc.x',
    )
    self.assertIn('spawn_wrong_argc.x:35:15-35:29', stderr)
    self.assertIn(
        'ArgCountMismatchError: Expected 0 argument(s) but got 2', stderr
    )

  def test_use_imported_type_as_expr(self):
    stderr = self._run(
        'xls/dslx/tests/errors/use_imported_type_as_expr.x',
    )
    self.assertIn(
        "Member named 'MyStruct' in module was not a constant", stderr
    )

  def test_imports_and_calls_nonexistent_fn(self):
    stderr = self._run(
        'xls/dslx/tests/errors/imports_and_calls_nonexistent_fn.x',
    )
    self.assertIn('imports_and_calls_nonexistent_fn.x:18:3-18:22', stderr)
    self.assertIn(
        "Attempted to refer to a module member mod_private_enum::f that doesn't"
        ' exist',
        stderr,
    )

  def test_imports_and_calls_proc_as_fn(self):
    stderr = self._run(
        'xls/dslx/tests/errors/imports_and_calls_proc_as_fn.x',
    )
    self.assertIn('imports_and_calls_proc_as_fn.x:18:3-18:21', stderr)
    self.assertIn(
        'Invocation callee `mod_simple_proc::p` is not a function',
        stderr,
    )

  def test_channel_direction_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/channel_direction_mismatch.x',
    )
    self._assert_type_mismatch('chan<u32[2]> in', 'chan<u32[2]> out', stderr)

  def test_checked_cast_bad_cast(self):
    stderr = self._run(
        'xls/dslx/tests/errors/checked_cast_error.x',
    )
    self.assertIn('unable to cast value u32:131071 to type uN[16]', stderr)

  def test_missing_semi(self):
    stderr = self._run(
        'xls/dslx/tests/errors/missing_semi.x',
    )
    self.assertIn('invocation callee must be', stderr)

  def test_apfloat_struct_constant(self):
    stderr = self._run(
        'xls/dslx/tests/errors/apfloat_struct_constant.x',
    )
    self.assertIn(
        "Name 'SOME_CONSTANT_THAT_DOES_NOT_EXIST' is not defined by the impl"
        ' for struct',
        stderr,
    )

  def test_apfloat_inf_accidental_struct(self):
    stderr = self._run(
        'xls/dslx/tests/errors/apfloat_inf_accidental_struct.x',
    )
    self.assertIn(
        "'inf' is not defined by the impl for struct 'APFloat'.",
        stderr,
    )

  def test_apfloat_inf_no_parametrics(self):
    stderr = self._run(
        'xls/dslx/tests/errors/apfloat_inf_no_parametrics.x',
    )
    self.assertIn(
        'Could not infer parametric(s): EXP_SZ, FRACTION_SZ of function `inf`',
        stderr,
    )

  def test_const_assert_never_instantiated(self):
    stderr = self._run(
        'xls/dslx/tests/errors/const_assert_never_instantiated.x',
    )
    self.assertIn(
        'const_assert! failure: `N == u32:42` constexpr environment: {N:'
        ' u32:64}',
        stderr,
    )

  def test_const_assert_non_constexpr(self):
    stderr = self._run(
        'xls/dslx/tests/errors/const_assert_non_constexpr.x',
    )
    self.assertIn(
        'const_assert! failure: `Y < u32:10` constexpr environment: {Y:'
        ' u32:11}',
        stderr,
    )

  def test_constexpr_rollover_warning(self):
    stderr = self._run(
        'xls/dslx/tests/errors/constexpr_rollover_warning.x',
    )
    self.assertIn('exceeds maximum limit', stderr)

  def test_module_level_const_assert_failure(self):
    stderr = self._run(
        'xls/dslx/tests/errors/module_level_const_assert_failure.x',
    )
    self.assertIn(
        'const_assert! failure: `TWO + TWO != FOUR` constexpr environment:'
        ' {FOUR: u32:4, TWO: u32:2}',
        stderr,
    )

  def test_user_defined_parametric_type(self):
    stderr = self._run(
        'xls/dslx/tests/errors/user_defined_parametric_given_type.x',
    )
    self.assertIn(
        'Expected parametric value, saw `uN[32]`',
        stderr,
    )

  def test_parametric_test_fn(self):
    stderr = self._run(
        'xls/dslx/tests/errors/parametric_test_fn.x',
    )
    self.assertIn(
        'Test functions cannot be parametric.',
        stderr,
    )

  def test_direct_recursion(self):
    stderr = self._run(
        'xls/dslx/tests/errors/direct_recursion.x',
    )
    self.assertIn('TypeInferenceError', stderr)
    self.assertIn(
        'Recursion of function `f` detected -- recursion is currently'
        ' unsupported.',
        stderr,
    )

  def test_self_reference_in_parametric_default(self):
    # Referencing the function name inside its own parametric default should be
    # a parse-time name error because the function name is not yet in scope
    # while parsing the signature.
    contents = 'fn p<N: u3, M: u32 = { p(u3:0) }>() { () }'
    tmp = self.create_tempfile(content=contents)
    stderr = self._run(
        tmp.full_path,
    )
    self.assertIn('ParseError', stderr)
    self.assertIn('Cannot find a definition for name: "p"', stderr)

  def test_duplicate_typedef_binding_in_module(self):
    stderr = self._run(
        'xls/dslx/tests/errors/duplicate_typedef_binding_in_module.x',
    )
    self.assertIn('ParseError', stderr)
    self.assertIn(
        'already contains a member named `A`',
        stderr,
    )

  def test_param_as_array_expression_type(self):
    stderr = self._run(
        'xls/dslx/tests/errors/param_as_array_expression_type.x',
    )
    self.assertIn('expr `x` is not constexpr', stderr)

  def test_array_with_negative_size(self):
    stderr = self._run(
        'xls/dslx/tests/errors/array_with_negative_size.x',
    )
    self._assert_sign_mismatch('s1', 'u32', stderr)

  def test_array_with_overlarge_size(self):
    stderr = self._run(
        'xls/dslx/tests/errors/array_with_overlarge_size.x',
    )
    self.assertIn('TypeInferenceError', stderr)
    self.assertIn(
        'uN[32] Dimension value is too large, high bit is set: 0x80000000',
        stderr,
    )

  def test_struct_instantiate_s32(self):
    stderr = self._run(
        'xls/dslx/tests/errors/struct_instantiate_s32.x',
    )
    self.assertIn('TypeInferenceError:', stderr)
    self.assertIn(
        'Attempted to instantiate non-struct type `NotAStruct`',
        stderr,
    )

  def test_mismatch_instantiation_vs_parametric_alias(self):
    stderr = self._run(
        'xls/dslx/tests/errors/mismatch_instantiation_vs_parametric_alias.x',
    )
    self._assert_size_mismatch('uN[3]', 'uN[2]', stderr)

  def test_struct_update_non_struct(self):
    stderr = self._run(
        'xls/dslx/tests/errors/struct_update_non_struct.x',
    )
    self._assert_type_mismatch('MyStruct', 'u32', stderr)

  def test_struct_update_non_struct_type(self):
    stderr = self._run(
        'xls/dslx/tests/errors/struct_update_non_struct_type.x',
    )
    self.assertIn('TypeInferenceError:', stderr)
    self.assertIn(
        'Attempted to instantiate non-struct type `MyNonStruct` as a struct',
        stderr,
    )

  def test_invalid_enum_attr_access(self):
    stderr = self._run(
        'xls/dslx/tests/errors/invalid_enum_attr_access.x',
    )
    self.assertIn(
        'name `foo` in `Foo` is undefined',
        stderr,
    )

  def test_warning_on_local_const_naming(self):
    stderr = self._run(
        'xls/dslx/tests/errors/warning_on_local_const_naming.x',
    )
    self.assertIn('Standard style is SCREAMING_SNAKE_CASE for constant', stderr)

  def test_import_a_parse_error_module(self):
    stderr = self._run(
        'xls/dslx/tests/errors/import_a_parse_error_module.x',
    )
    self.assertIn('ParseError: Expected start of an expression; got: +', stderr)

  def test_assert_with_false_predicate(self):
    stderr = self._run(
        'xls/dslx/tests/errors/assert_with_false_predicate.x',
    )
    self.assertIn('The program being interpreted failed! oh_no', stderr)

  def test_warning_on_assert_pattern(self):
    stderr = self._run(
        'xls/dslx/tests/errors/warning_on_assert_pattern.x',
        enable_warnings={'should_use_assert'},
    )
    self.assertIn('pattern should be replaced with `assert!', stderr)

  def test_gh1772(self):
    stderr = self._run(
        'xls/dslx/tests/errors/gh1772.x',
    )
    self._assert_size_mismatch('u17', 'uN[5]', stderr)

  def test_two_explicit_parametric_errors(self):
    stderr = self._run(
        'xls/dslx/tests/errors/two_explicit_parametric_errors.x',
    )
    self._assert_size_mismatch('u2', 'u3', stderr)

  def test_gh1373(self):
    stderr = self._run(
        'xls/dslx/tests/errors/gh1373.x',
    )
    self.assertIn('TypeInferenceError:', stderr)
    self.assertIn(
        "Struct 'X' has no impl defining 'Y0'",
        stderr,
    )

  def test_deeply_nested_type_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/deeply_nested_type_mismatch.x',
    )
    self._assert_size_mismatch('u33', 'u32', stderr)

  def test_colon_ref_nonexistent_within_import(self):
    stderr = self._run(
        'xls/dslx/tests/errors/colon_ref_nonexistent_within_import.x',
    )
    self.assertIn('TypeInferenceError:', stderr)
    self.assertIn(
        'Attempted to refer to a module member mod_empty::DoesNotExist that'
        " doesn't exist",
        stderr,
    )

  def test_nested_tuple_type_mismatch(self):
    stderr = self._run(
        'xls/dslx/tests/errors/nested_tuple_type_mismatch.x',
    )
    self.assertIn('Cannot match a 4-element tuple to 2 values', stderr)

  def test_assert_in_proc(self):
    stderr = self._run(
        'xls/dslx/tests/errors/assert_in_proc.x',
    )
    self.assertIn(
        'The program being interpreted failed! always_fail_assert', stderr
    )

  def test_width_slice_of_non_type_size(self):
    stderr = self._run(
        'xls/dslx/tests/errors/gh_1472.x',
    )
    self.assertIn(
        'TypeInferenceError: Expected a type, got `float32::F32_FRACTION_SZ`',
        stderr,
    )

  def test_gh_1473(self):
    stderr = self._run(
        'xls/dslx/tests/errors/gh_1473.x',
    )
    self.assertIn(
        'Could not infer parametric(s): V of function `uadd_with_overflow`',
        stderr,
    )

  def test_nominal_type_mismatch(self):
    # When the types are structurally identical and also have the same name by
    # virtue of being defined in two different modules, we fully qualify the
    # module where the struct came from in the error message.
    stderr = self._run(
        'xls/dslx/tests/errors/nominal_type_mismatch.x',
    )
    self._assert_type_mismatch('MyStruct', 'MyStruct', stderr)

  def test_imports_and_calls_private_parametric(self):
    stderr = self._run(
        'xls/dslx/tests/errors/imports_and_calls_private_parametric.x',
    )
    self.assertIn(
        'Attempted to refer to a module member mod_private_parametric::p that'
        ' is not public',
        stderr,
    )

  def test_update_builtin_non_array(self):
    stderr = self._run(
        'xls/dslx/tests/errors/update_builtin_non_array.x',
    )
    self._assert_type_mismatch('u32', 'Any[N]', stderr)

  def test_unsized_array_type(self):
    stderr = self._run(
        'xls/dslx/tests/errors/unsized_array_type.x',
    )
    self.assertIn('ParseError:', stderr)
    self.assertIn(
        'Unsized arrays are not supported, a (constant) size is required.',
        stderr,
    )

  def test_already_exhaustive_match_warning(self):
    stderr = self._run(
        'xls/dslx/tests/errors/unnecessary_trailing_match_pattern.x',
        enable_warnings={'already_exhaustive_match'},
        want_err_retcode=True,
    )
    self.assertIn('Match is already exhaustive', stderr)

  def test_keyword_parameter_name_warning_default_off(self):
    stderr = self._run(
        'xls/dslx/tests/errors/warning_on_verilog_keyword_parameter_name.x',
        want_err_retcode=False,
    )
    self.assertNotIn('Verilog/SystemVerilog keyword', stderr)

    stderr = self._run(
        'xls/dslx/tests/errors/warning_on_verilog_keyword_parameter_name.x',
        enable_warnings={'verilog_keyword_name'},
        want_err_retcode=True,
    )
    self.assertIn('Verilog/SystemVerilog keyword', stderr)

  def test_keyword_struct_member_name_warning_default_off(self):
    stderr = self._run(
        'xls/dslx/tests/errors/warning_on_verilog_keyword_struct_member_name.x',
        want_err_retcode=False,
    )
    self.assertNotIn('Verilog/SystemVerilog keyword', stderr)

    stderr = self._run(
        'xls/dslx/tests/errors/warning_on_verilog_keyword_struct_member_name.x',
        enable_warnings={'verilog_keyword_name'},
        want_err_retcode=True,
    )
    self.assertIn('Struct member name `input`', stderr)
    self.assertIn('Verilog/SystemVerilog keyword', stderr)

  def test_logical_and_on_functions(self):
    stderr = self._run(
        'xls/dslx/tests/errors/logical_and_on_functions.x',
    )
    self._assert_type_mismatch('(u32) -> bool', 'bool', stderr)

  def test_if_without_else_returning_mismatching_type(self):
    stderr = self._run(
        'xls/dslx/tests/errors/if_without_else_returning_mismatching_type.x',
    )
    self._assert_type_mismatch('()', 'u32', stderr)


if __name__ == '__main__':
  test_base.main()
