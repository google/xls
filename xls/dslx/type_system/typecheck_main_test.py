# Copyright 2022 The XLS Authors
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

# pylint: disable=missing-function-docstring

"""Tests for typecheck_main."""

from collections.abc import Sequence
import os
import subprocess as subp

from absl.testing import absltest
from xls.common import runfiles

_TYPECHECK_MAIN_PATH = runfiles.get_path('xls/dslx/type_system/typecheck_main')


class TypecheckMainTest(absltest.TestCase):

  def _run_typecheck_main(
      self, content: str, flags: Sequence[str] = ()
  ) -> subp.CompletedProcess[str]:
    f = self.create_tempfile(content=content)
    return subp.run(
        [_TYPECHECK_MAIN_PATH, f.full_path, *flags],
        encoding='utf-8',
        check=True,
        stdout=subp.PIPE,
        stderr=subp.PIPE,
    )

  def test_module_with_import(self):
    mod_path = runfiles.get_path('xls/dslx/tests/mod_const_enum_importer.x')
    basedir = mod_path
    for _ in range(3):
      basedir, _ = os.path.split(basedir)
    output = subp.check_output(
        [_TYPECHECK_MAIN_PATH, mod_path, '--dslx_path=' + basedir],
        encoding='utf-8',
    )
    self.assertIn('TYPE_ANNOTATION :: `mod_simple_const_enum::MyEnum`', output)

  def test_one_hot_does_not_crash_pretty_print(self):
    content = """fn f(x: u8) -> u9 {
  one_hot(x, false)
}"""
    p = self._run_typecheck_main(content)
    self.assertEqual(p.returncode, 0)
    self.assertNotIn('Could not find node with kind', p.stderr)

  def test_bool_update_does_not_crash_pretty_print(self):
    p = self._run_typecheck_main("""fn f() -> bool[1] {
  update(bool[1]:[false], u1:0, true)
}""")
    self.assertEqual(p.returncode, 0)
    self.assertIn('update(bool[1]:[false], u1:0, true)', p.stdout)
    self.assertNotIn('<no-file>', p.stdout)
    self.assertNotIn('Could not find module: <no-file>', p.stderr)

  def test_bit_slice_update_does_not_crash_pretty_print(self):
    p = self._run_typecheck_main("""fn f() -> u8 {
  bit_slice_update(u8:0, u3:0, true)
}""")
    self.assertEqual(p.returncode, 0)
    self.assertIn('bit_slice_update(u8:0, u3:0, true)', p.stdout)
    self.assertNotIn('<no-file>', p.stdout)
    self.assertNotIn('Could not find module: <no-file>', p.stderr)

  def test_disable_warnings_as_errors(self):
    content = 'fn f() { let x = u32:42; }'
    f = self.create_tempfile(content=content)
    p = subp.run(
        [_TYPECHECK_MAIN_PATH, f.full_path, '--warnings_as_errors=false'],
        encoding='utf-8',
        check=True,
        stderr=subp.PIPE,
    )
    self.assertEqual(p.returncode, 0)
    self.assertIn('not used', p.stderr)

  def test_disable_warning(self):
    content = 'fn f() { let x = u32:42; }'
    f = self.create_tempfile(content=content)
    p = subp.run(
        [
            _TYPECHECK_MAIN_PATH,
            f.full_path,
            '--disable_warnings=unused_definition',
        ],
        encoding='utf-8',
        check=True,
        stderr=subp.PIPE,
    )
    self.assertEqual(p.returncode, 0)
    self.assertNotIn('not used', p.stderr)

  def test_non_const_match_pattern_warning(self):
    # The pattern compares against the parameter y, even though the arm body
    # looks like it could be returning a freshly bound y.
    content = """fn f(x: bool, y: bool) -> bool {
      match x { y => y, _ => false }
    }"""
    result = self._run_typecheck_main(content)
    self.assertNotIn('compares against the outer binding', result.stderr)

    with self.assertRaises(subp.CalledProcessError) as error:
      self._run_typecheck_main(
          content, ['--enable_warnings=non_const_match_pattern']
      )
    self.assertIn('compares against the outer binding', error.exception.stderr)

    result = self._run_typecheck_main(
        content, ['--disable_warnings=non_const_match_pattern']
    )
    self.assertNotIn('compares against the outer binding', result.stderr)

  def test_enable_warning(self):
    content = """fn already_exhaustive_match(x: u1) -> u32 {
      match x {
        false => u32:0,
        true => u32:1,
        _ => u32:2,
      }
    }"""
    f = self.create_tempfile(content=content)
    p = subp.run(
        [
            _TYPECHECK_MAIN_PATH,
            f.full_path,
            '--enable_warnings=already_exhaustive_match',
        ],
        encoding='utf-8',
        check=False,
        stderr=subp.PIPE,
    )
    self.assertIsNotNone(p.returncode)
    self.assertNotEqual(p.returncode, 0)
    self.assertIn('Match is already exhaustive', p.stderr)


if __name__ == '__main__':
  absltest.main()
