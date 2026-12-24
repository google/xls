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

"""Tests the documented IR-to-netlist equivalence check example."""

import subprocess

from absl.testing import absltest
from xls.common import runfiles


class LecMainTest(absltest.TestCase):

  def test_documented_example(self):
    output = subprocess.check_output([
        runfiles.get_path('xls/tools/lec_main'),
        '--ir_path=' + runfiles.get_path('xls/tools/testdata/lec_example.ir'),
        '--netlist_path=' + runfiles.get_path('xls/tools/testdata/lec_example.v'),
        '--netlist_module_name=main',
        '--cell_lib_path=' + runfiles.get_path(
            'xls/tools/testdata/lec_example.lib'
        ),
    ]).decode('utf-8')

    self.assertIn('satisfiable: false', output)


if __name__ == '__main__':
  absltest.main()
