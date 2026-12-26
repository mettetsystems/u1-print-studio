"""Stream a text G-code file without executing any commands."""
import collections
import hashlib
import json
import re
import sys


def inspect_file(path):
    digest = hashlib.sha256()
    counts = collections.Counter()
    events = []
    lines = 0
    with open(path, 'rb') as stream:
        for lines, raw in enumerate(stream, 1):
            if b'\0' in raw or (lines == 1 and raw.startswith((b'GCDE', b'PK\x03\x04'))):
                raise ValueError('Expected plain text G-code. Extract or convert a copy first.')
            digest.update(raw)
            line = raw.decode('utf-8-sig' if lines == 1 else 'utf-8').split(';',1)[0].strip().upper()
            match = re.match(r'^(?:N\d+\s*)?([GMT]\d+(?:\.\d+)?|[A-Z_]+)',line)
            if not match:
                continue
            op = match[1]
            counts[op] += 1
            if len(events)<100 and (op.startswith('T') or op in {
                'M0','M1','M25','M600','M104','M109','M140','M190','M220','M221',
                'G90','G91','M82','M83','PAUSE','RESUME'}):
                events.append([lines,line[:160]])
    return dict(lines=lines,sha256=digest.hexdigest(),counts=counts,first_100_events=events)


if __name__ == '__main__':
    print(json.dumps(inspect_file(sys.argv[1]),indent=2))
