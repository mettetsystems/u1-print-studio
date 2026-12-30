# Stream a text G-code file without executing any commands.
#
# Role: read-only inspection for the studio, the skill workflow and the MCP
# tool inspect_gcode. The file is treated as untrusted data. This module never
# sends machine commands, never rewrites the file, and never interprets macros
# beyond counting the leading token. Checksummed or binary containers are
# rejected so a later editor does not silently corrupt them.
#
# Output dict: lines (count), sha256 of the raw bytes, counts (Counter of
# opcodes), first_100_events (list of [line_number, truncated_line] for tool
# changes, pauses, temperatures, positioning/extrusion mode and similar).
import collections
import hashlib
import json
import re
import sys


def inspect_file(path):
    """Hash, count opcodes and collect the first interesting events.

    Inputs:
      path: filesystem path to a plain-text G-code file.
    Outputs:
      dict with lines, sha256, counts, first_100_events.
    Side effects: reads the file; does not write.
    Units: none. Line numbers are 1-based. The hash covers original bytes
      including comments and line endings.
    Raises ValueError for NUL bytes or for files that start with GCDE or a
      ZIP local-file header (binary G-code / 3MF-style containers).
    """
    digest = hashlib.sha256()
    counts = collections.Counter()
    events = []
    lines = 0
    with open(path, 'rb') as stream:
        for lines, raw in enumerate(stream, 1):
            # Binary G-code (GCDE) and ZIP/3MF (PK) are not plain text.
            if b'\0' in raw or (lines == 1 and raw.startswith((b'GCDE', b'PK\x03\x04'))):
                raise ValueError('Expected plain text G-code. Extract or convert a copy first.')
            digest.update(raw)
            # First line may carry a UTF-8 BOM; later lines are plain UTF-8.
            # Comments after ';' are dropped before opcode matching so a
            # commented T1 or M600 is not counted as a real command.
            line = raw.decode('utf-8-sig' if lines == 1 else 'utf-8').split(';',1)[0].strip().upper()
            # Optional N-word line numbers, then a G/M/T code or a named macro.
            match = re.match(r'^(?:N\d+\s*)?([GMT]\d+(?:\.\d+)?|[A-Z_]+)',line)
            if not match:
                continue
            op = match[1]
            counts[op] += 1
            # Cap the event list at 100 so a long print does not flood the UI.
            # Only tool changes, pauses, heater waits, speed/flow overrides,
            # absolute/relative modes and extrusion modes are recorded.
            if len(events)<100 and (op.startswith('T') or op in {
                'M0','M1','M25','M600','M104','M109','M140','M190','M220','M221',
                'G90','G91','M82','M83','PAUSE','RESUME'}):
                events.append([lines,line[:160]])
    return dict(lines=lines,sha256=digest.hexdigest(),counts=counts,first_100_events=events)


if __name__ == '__main__':
    print(json.dumps(inspect_file(sys.argv[1]),indent=2))
