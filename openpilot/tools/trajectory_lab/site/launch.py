#!/usr/bin/env python3
"""Open the local viewer with byte-range media support. Stop the server with Ctrl-C."""

import argparse
import http.server
import mimetypes
import re
import sys
import webbrowser
from urllib.parse import unquote, urlsplit
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATIC = {'index.html', 'lab.css', 'camera.js', 'data.js', 'research.js', 'lab.js', 'surround.js', 'Blind-kit.zip', 'Surround-view.mp4', 'README.md'}
TYPES = {'.js': 'text/javascript', '.mp4': 'video/mp4', '.jsonl': 'text/plain', '.md': 'text/plain', '.csv': 'text/csv'}


class Handler(http.server.BaseHTTPRequestHandler):
  def log_message(self, *args):
    pass

  def do_HEAD(self):
    self.serve(False)

  def do_GET(self):
    self.serve(True)

  def serve(self, send):
    if self.headers.get('Host') != f'127.0.0.1:{self.server.server_port}':
      self.send_error(403)
      return
    if self.headers.get('Sec-Fetch-Site', 'none') not in ('none', 'same-origin'):
      self.send_error(403)
      return
    url = unquote(urlsplit(self.path).path)
    path = Path('index.html' if url == '/' else url[1:])
    if '\0' in url or not path.parts or '..' in path.parts or (str(path) not in STATIC and path.parts[0] not in ('results', 'media')):
      self.send_error(404)
      return
    target = (ROOT / path).resolve()
    if (
      ROOT not in target.parents
      or not target.is_file()
      or target.suffix.lower() not in ('.mp4', '.css', '.js', '.jpg', '.json', '.jsonl', '.csv', '.html', '.zip', '.txt', '.md')
    ):
      self.send_error(404)
      return
    total = target.stat().st_size
    left = 0
    right = total - 1
    header = self.headers.get('Range')
    if header:
      fields = re.fullmatch(r'bytes=(\d{0,18})-(\d{0,18})', header.strip())
      if fields and any(fields.groups()):
        first, last = fields.groups()
        if first:
          left = int(first)
          right = min(right, int(last)) if last else right
        else:
          left = max(0, total - int(last))
      else:
        left = total
      if left > right:
        self.send_response(416)
        self.send_header('Content-Range', f'bytes */{total}')
        self.end_headers()
        return
      self.send_response(206)
      self.send_header('Content-Range', f'bytes {left}-{right}/{total}')
    else:
      self.send_response(200)
    self.send_header('Accept-Ranges', 'bytes')
    self.send_header('Content-Type', TYPES.get(target.suffix, mimetypes.guess_type(str(target))[0] or 'application/octet-stream'))
    self.send_header('Content-Length', str(right - left + 1))
    self.send_header('X-Content-Type-Options', 'nosniff')
    self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
    self.send_header('Referrer-Policy', 'no-referrer')
    self.send_header('Cache-Control', 'no-cache')
    self.end_headers()
    if not send:
      return
    with target.open('rb') as f:
      f.seek(left)
      count = right - left + 1
      try:
        while count:
          b = f.read(min(131072, count))
          if not b:
            break
          self.wfile.write(b)
          count -= len(b)
      except (BrokenPipeError, ConnectionResetError):
        return


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--no-browser', action='store_true')
  parser.add_argument('--review', action='store_true', help='Open the camera and simulation study')
  args = parser.parse_args()
  if args.review and not (ROOT / 'results/review/index.html').is_file():
    parser.error('Camera results have not been built in this copy')
  with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as httpd:
    address = f'http://127.0.0.1:{httpd.server_port}/'
    if args.review:
      address += 'results/review/index.html'
    print(address, flush=True)
    if not args.no_browser:
      print('Drive Lab is local. Press Control-C to stop.', file=sys.stderr)
      webbrowser.open(address)
    try:
      httpd.serve_forever()
    except KeyboardInterrupt:
      pass


if __name__ == '__main__':
  main()
