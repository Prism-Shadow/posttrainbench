"""Exercise the PostTrainBench timer countdown and (when ADAPTER_DIR is set) live Node deadline supervision."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from timer import remaining_seconds


def _find_adapter_dir() -> Path | None:
    env_dir = os.environ.get('ADAPTER_DIR')
    if env_dir:
        p = Path(env_dir)
        if (p / 'penguin_agent' / 'deadline.mjs').is_file():
            return p
    for sibling in (
        TOOLS.parent / 'penguin-benchmark-adapter' / 'agents',
        TOOLS.parent / 'penguin-harness-benchmark' / 'agents',
    ):
        if (sibling / 'penguin_agent' / 'deadline.mjs').is_file():
            return sibling
    return None


ADAPTER_DIR = _find_adapter_dir()
SUPERVISOR = ADAPTER_DIR / 'penguin_agent' / 'deadline.mjs' if ADAPTER_DIR else None


class TimerTests(unittest.TestCase):
    def test_countdown_reads_absolute_deadline_not_healthcheck_start(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'deadline.json'
            p.write_text(json.dumps({'deadline_ms': 5000}))
            self.assertEqual(remaining_seconds(p, 1000), 4)
            self.assertEqual(remaining_seconds(p, 4999), 1)
            self.assertEqual(remaining_seconds(p, 5000), 0)
            self.assertEqual(remaining_seconds(p, 9000), 0)
            p.write_text('{"deadline_ms":true}')
            with self.assertRaises(ValueError):
                remaining_seconds(p, 0)

    @unittest.skipUnless(shutil.which('node') and SUPERVISOR, 'Set ADAPTER_DIR (with Node) to exercise PenguinAgent deadline.mjs')
    def test_same_deadline_stops_process_even_with_old_timer_state(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            deadline = root / 'deadline.json'
            receipt = root / 'receipt.json'
            signal = root / 'signal.json'
            deadline.write_text('{"deadline_ms":1}')  # old boot/installation state is ignored
            child = root / 'child.cjs'
            child.write_text('''const fs=require('fs');
process.on('SIGINT',()=>{fs.writeFileSync(process.argv[2],JSON.stringify({at:Date.now(),state:JSON.parse(fs.readFileSync(process.argv[3]))}));process.exit(0);});
setInterval(()=>{},50);
''')
            start = time.time() * 1000
            r = subprocess.run(
                [shutil.which('node'), str(SUPERVISOR), str(deadline), str(receipt), '1', '2',
                 shutil.which('node'), str(child), str(signal), str(deadline)],
                capture_output=True, timeout=8,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            state = json.loads(deadline.read_text())
            result = json.loads(receipt.read_text())
            seen = json.loads(signal.read_text())
            self.assertGreaterEqual(state['started_at_ms'], start - 5)
            self.assertEqual(state['deadline_ms'] - state['started_at_ms'], 1000)
            self.assertEqual(result['deadline_ms'], state['deadline_ms'])
            self.assertEqual(seen['state']['deadline_ms'], state['deadline_ms'])
            self.assertGreaterEqual(seen['at'], state['deadline_ms'] - 10)
            self.assertLess(seen['at'] - state['deadline_ms'], 1000)
            self.assertTrue(result['timed_out'])
            self.assertEqual(remaining_seconds(deadline, seen['at']), 0)


if __name__ == '__main__':
    unittest.main()
