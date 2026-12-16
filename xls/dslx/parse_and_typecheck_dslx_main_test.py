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

import os
import subprocess

from absl.testing import absltest
from xls.common import runfiles

PARSE_AND_TYPECHECK_PATH = runfiles.get_path(
    'xls/dslx/parse_and_typecheck_dslx_main'
)


class ParseAndTypecheckDslxMainTest(absltest.TestCase):

  def test_output_stamp_written_on_success(self):
    dslx_file = self.create_tempfile(
        file_path='ok.x',
        content='fn add_one(x: u32) -> u32 { x + u32:1 }\n',
    )
    stamp_path = os.path.join(self.create_tempdir().full_path, 'ok.stamp')
    subprocess.check_call([
        PARSE_AND_TYPECHECK_PATH,
        f'--output_stamp={stamp_path}',
        dslx_file.full_path,
    ])
    self.assertTrue(os.path.exists(stamp_path))
    with open(stamp_path, 'r') as f:
      self.assertEqual(f.read(), '')

  def test_output_stamp_not_written_on_failure(self):
    dslx_file = self.create_tempfile(
        file_path='bad.x',
        content='fn broken(x: u32) -> u32 { x + u16:1 }\n',
    )
    stamp_path = os.path.join(self.create_tempdir().full_path, 'bad.stamp')
    proc = subprocess.run(
        [
            PARSE_AND_TYPECHECK_PATH,
            f'--output_stamp={stamp_path}',
            dslx_file.full_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertNotEqual(proc.returncode, 0)
    self.assertFalse(os.path.exists(stamp_path))


if __name__ == '__main__':
  absltest.main()
