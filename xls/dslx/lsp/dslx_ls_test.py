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

"""Tests for the dslx_ls language server binary."""

from collections.abc import Mapping, Sequence
import json
import subprocess
from typing import Any

from xls.common import runfiles
from xls.common import test_base

# LSP base protocol separates header lines from the JSON body with CRLF CRLF.
_LSP_HEADER_SEPARATOR = b'\r\n\r\n'


def _encode_lsp_message(payload: Mapping[str, Any]) -> bytes:
  """Encodes a JSON-RPC payload with LSP Content-Length framing."""
  body = json.dumps(payload).encode('utf-8')
  header = (
      f'Content-Length: {len(body)}'.encode('ascii') + _LSP_HEADER_SEPARATOR
  )
  return header + body


def _decode_lsp_messages(stream_bytes: bytes) -> Sequence[Mapping[str, Any]]:
  """Decodes all LSP Content-Length framed JSON-RPC messages from bytes."""
  messages: list[dict[str, Any]] = []
  offset = 0
  total_length = len(stream_bytes)
  while offset < total_length:
    header_end = stream_bytes.find(_LSP_HEADER_SEPARATOR, offset)
    if header_end == -1:
      raise ValueError(f'Missing LSP header separator at offset {offset}')
    header_text = stream_bytes[offset:header_end].decode('ascii')
    content_length = None
    for header_line in header_text.split('\r\n'):
      name, _, value = header_line.partition(':')
      if name.strip().lower() == 'content-length':
        content_length = int(value.strip())
    if content_length is None:
      raise ValueError(f'Missing Content-Length header in: {header_text!r}')
    # Advance past the trailing CRLF CRLF separator to the start of the JSON
    # body.
    body_start = header_end + len(_LSP_HEADER_SEPARATOR)
    body_end = body_start + content_length
    if body_end > total_length:
      raise ValueError(
          f'Truncated LSP body: expected {content_length} bytes at'
          f' {body_start}, got {total_length - body_start}'
      )
    messages.append(json.loads(stream_bytes[body_start:body_end]))
    offset = body_end
  return messages


def _did_open(uri: str, text: str) -> bytes:
  return _encode_lsp_message({
      'jsonrpc': '2.0',
      'method': 'textDocument/didOpen',
      'params': {
          'textDocument': {
              'uri': uri,
              'languageId': 'dslx',
              'version': 1,
              'text': text,
          }
      },
  })


def _did_close(uri: str) -> bytes:
  return _encode_lsp_message({
      'jsonrpc': '2.0',
      'method': 'textDocument/didClose',
      'params': {'textDocument': {'uri': uri}},
  })


def _published_diagnostic_counts(
    dslx_path: str, requests: bytes
) -> Sequence[tuple[str, int]]:
  """Runs dslx_ls on `requests` and returns published (uri, #diagnostics)."""
  shutdown = _encode_lsp_message(
      {'jsonrpc': '2.0', 'id': 1, 'method': 'shutdown', 'params': None}
  )
  completed = subprocess.run(
      [
          runfiles.get_path('xls/dslx/lsp/dslx_ls'),
          f'--stdlib_path={dslx_path}',
          f'--dslx_path={dslx_path}',
      ],
      input=requests + shutdown,
      stdout=subprocess.PIPE,
      check=True,
  )
  return [
      (m['params']['uri'], len(m['params']['diagnostics']))
      for m in _decode_lsp_messages(completed.stdout)
      if m.get('method') == 'textDocument/publishDiagnostics'
  ]


class DslxLsTest(test_base.TestCase):

  def test_encode_lsp_message(self) -> None:
    payload = {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize'}
    encoded = _encode_lsp_message(payload)
    header, separator, body = encoded.partition(_LSP_HEADER_SEPARATOR)
    self.assertEqual(separator, _LSP_HEADER_SEPARATOR)
    self.assertEqual(header, f'Content-Length: {len(body)}'.encode('ascii'))
    self.assertEqual(json.loads(body), payload)

  def test_decode_lsp_messages(self) -> None:
    first = b'{"id": 1}'
    second = b'{"id": 2, "result": null}'
    stream = (
        f'Content-Length: {len(first)}\r\n\r\n'.encode('ascii')
        + first
        + 'Content-Type: application/vscode-jsonrpc\r\nContent-Length:'
        f' {len(second)}\r\n\r\n'.encode('ascii')
        + second
    )
    self.assertEqual(
        _decode_lsp_messages(stream),
        [{'id': 1}, {'id': 2, 'result': None}],
    )

  def test_decode_lsp_messages_missing_separator(self) -> None:
    with self.assertRaisesRegex(ValueError, 'Missing LSP header separator'):
      _decode_lsp_messages(b'Content-Length: 2\r\n{}')

  def test_decode_lsp_messages_missing_content_length(self) -> None:
    with self.assertRaisesRegex(ValueError, 'Missing Content-Length header'):
      _decode_lsp_messages(b'Content-Type: application/json\r\n\r\n{}')

  def test_decode_lsp_messages_truncated_body(self) -> None:
    with self.assertRaisesRegex(ValueError, 'Truncated LSP body'):
      _decode_lsp_messages(b'Content-Length: 10\r\n\r\n{}')

  def test_encode_decode_roundtrip(self) -> None:
    payload = {'jsonrpc': '2.0', 'id': 7, 'params': {'ok': True}}
    self.assertEqual(
        _decode_lsp_messages(_encode_lsp_message(payload)), [payload]
    )

  def test_initialize_returns_spec_compliant_server_capabilities(self) -> None:
    request = _encode_lsp_message({
        'jsonrpc': '2.0',
        'id': 1,
        'method': 'initialize',
        'params': {'capabilities': {}},
    }) + _encode_lsp_message({
        'jsonrpc': '2.0',
        'id': 2,
        'method': 'shutdown',
        'params': None,
    })
    completed = subprocess.run(
        [
            runfiles.get_path('xls/dslx/lsp/dslx_ls'),
            f'--stdlib_path={self.create_tempdir().full_path}',
        ],
        input=request,
        stdout=subprocess.PIPE,
        check=True,
    )
    response = _decode_lsp_messages(completed.stdout)
    self.assertEqual(
        response[0]['result']['capabilities'],
        {
            'textDocumentSync': {'openClose': True, 'change': 2},
            'documentSymbolProvider': True,
            'inlayHintProvider': True,
            'definitionProvider': True,
            'documentLinkProvider': {'resolveProvider': False},
            'renameProvider': True,
            'documentHighlightProvider': True,
            'documentFormattingProvider': True,
        },
    )

  def test_did_close_clears_diagnostics(self) -> None:
    tempdir = self.create_tempdir()
    uri = f'file://{tempdir.full_path}/broken.x'
    self.assertEqual(
        _published_diagnostic_counts(
            tempdir.full_path,
            _did_open(uri, 'fn f() -> u32 { u1:0 }') + _did_close(uri),
        ),
        [(uri, 1), (uri, 0)],
    )

  def test_did_close_reevaluates_importers_against_disk(self) -> None:
    tempdir = self.create_tempdir()
    # The buffer for imported.x defines `g`, but the file on disk does not.
    imported = tempdir.create_file(
        'imported.x', content='pub fn f() -> u32 { u32:0 }'
    )
    imported_uri = f'file://{imported.full_path}'
    importer_uri = f'file://{tempdir.full_path}/importer.x'
    self.assertEqual(
        _published_diagnostic_counts(
            tempdir.full_path,
            _did_open(imported_uri, 'pub fn g() -> u32 { u32:1 }')
            + _did_open(
                importer_uri,
                'import imported;\nfn main() -> u32 { imported::g() }',
            )
            + _did_close(imported_uri),
        ),
        [
            (imported_uri, 0),
            (importer_uri, 0),
            # On close, imported.x gets its diagnostics cleared and importer.x
            # is re-evaluated against the on-disk contents, which lack `g`.
            (imported_uri, 0),
            (importer_uri, 1),
        ],
    )


if __name__ == '__main__':
  test_base.main()
