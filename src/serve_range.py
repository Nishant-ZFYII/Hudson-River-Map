#!/usr/bin/env python3
"""Static server with HTTP Range support.

Potree 2.0 streams octree nodes with byte-range requests; http.server ignores
Range and returns the whole 273 MB file for every node, which makes the viewer
either hang or blow out memory.
"""
import os, re, sys
from http.server import HTTPServer, SimpleHTTPRequestHandler

class H(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_GET(self):
        rng = self.headers.get('Range')
        if not rng:
            return super().do_GET()
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return super().do_GET()
        size = os.path.getsize(path)
        m = re.match(r'bytes=(\d*)-(\d*)', rng.strip())
        if not m:
            return super().do_GET()
        a, b = m.group(1), m.group(2)
        if a == '':                       # suffix range
            length = int(b); start = max(0, size - length); end = size - 1
        else:
            start = int(a); end = int(b) if b else size - 1
        end = min(end, size - 1)
        if start > end:
            self.send_response(416); self.send_header('Content-Range', 'bytes */%d' % size)
            self.end_headers(); return
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(path))
        self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        self.send_header('Content-Length', str(end - start + 1))
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            remain = end - start + 1
            while remain > 0:
                chunk = f.read(min(1 << 20, remain))
                if not chunk:
                    break
                self.wfile.write(chunk); remain -= len(chunk)

    def log_message(self, fmt, *a):
        sys.stderr.write('%s %s\n' % (self.address_string(), fmt % a)); sys.stderr.flush()

if __name__ == '__main__':
    os.chdir(sys.argv[2] if len(sys.argv) > 2 else '.')
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8777
    HTTPServer(('127.0.0.1', port), H).serve_forever()
