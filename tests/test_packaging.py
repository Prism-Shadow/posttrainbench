"""Offline contracts; real-data preparation is separately gated on authorized inputs."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from common import CATALOG, ROOT, UPSTREAM_COMMIT, catalog, file_hashes, validate_prepared
import catalog as renderer
from run import plans, resolve_adapter_dir


class PackagingTests(unittest.TestCase):
    def test_catalog_is_complete_product(self):
        tasks = catalog()['tasks']
        self.assertEqual(len(tasks), 24)
        self.assertEqual(len({t['task_id'] for t in tasks}), 24)
        self.assertEqual(len({t['benchmark'] for t in tasks}), 6)
        self.assertEqual(len({t['model_id'] for t in tasks}), 4)
        self.assertEqual(len({(t['benchmark'], t['model_id']) for t in tasks}), 24)
        job = json.loads((CATALOG / 'job.yaml').read_text())
        self.assertEqual(set(job['datasets'][0]['task_names']), {t['task_id'] for t in tasks})
        self.assertEqual(job['agents'][0]['kwargs']['run_timeout'], 'task')
        self.assertEqual(job['n_concurrent_trials'], 1)
        self.assertEqual(job['agents'][0]['override_setup_timeout_sec'], 900)
        self.assertEqual(job['agents'][0]['kwargs']['deadline_file'], '/tmp/ptb-penguin-deadline.json')

    def test_package_is_lightweight_and_repeatable(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            renderer.generate(Path(a), preview=True)
            renderer.generate(Path(b), preview=True)
            self.assertEqual(file_hashes(Path(a)), file_hashes(Path(b)))
            files = [p for p in Path(a).rglob('*') if p.is_file()]
            self.assertEqual(len(files), 73)
            cfg = tomllib.loads((Path(a) / 'benchmark_config.toml').read_text())
            self.assertEqual(cfg['status'], 'draft')
            self.assertEqual(cfg['data_url'], renderer.DEFAULT_DATA_REPO_URL)
            for p in Path(a).glob('CASE-*/task_config.toml'):
                tc = tomllib.loads(p.read_text())
                self.assertEqual(tc['id'], p.parent.name)
                self.assertRegex(tc['id'], r'^CASE-[0-9]{3}-[a-z0-9-]+$')
                self.assertEqual(tc['budget'], dict(timeout=36000, cpus=16, ram=128, disk=400, gpus=1))
            for p in Path(a).glob('CASE-*/statement/README.md'):
                text = p.read_text()
                self.assertNotIn('--execute', text)
                self.assertIn('Review preview only', text)
                self.assertNotIn('../../../../data', text)
                self.assertIn('full Harbor/Modal', text)

    def test_package_requires_verified_revision_and_uses_absolute_links(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'integration-ref'):
                renderer.generate(Path(d))
            sha = '1' * 40
            with patch.object(renderer, 'validate_revision') as validate:
                renderer.generate(Path(d), sha)
                validate.assert_called_once_with(sha, ROOT)
            cfg = tomllib.loads((Path(d) / 'benchmark_config.toml').read_text())
            self.assertEqual(cfg['status'], 'published')
            self.assertEqual(cfg['data_url'], renderer.DEFAULT_DATA_REPO_URL)
            for p in Path(d).glob('CASE-*/statement/README.md'):
                text = p.read_text()
                self.assertIn('/blob/' + sha + '/README.md#prepare-once', text)
                self.assertIn('git fetch --depth 1 origin ' + sha, text)
                self.assertIn('checkout --detach ' + sha, text)
                self.assertIn('/tree/' + UPSTREAM_COMMIT + '/src/harbor_adapter', text)
                self.assertIn('export ADAPTER_DIR=', text)
                self.assertIn('/blob/main/agents/README.md', text)
                self.assertNotIn('../../../../data', text)
                self.assertIn('--execute', text)

    def test_old_head_and_changed_files_are_not_a_valid_revision(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            def git(*args):
                return subprocess.check_output(['git', '-C', d, *args], text=True, stderr=subprocess.DEVNULL).strip()
            git('init')
            git('config', 'user.name', 'Fixture')
            git('config', 'user.email', 'fixture@example.invalid')
            (repo / 'README.md').write_text('fixture')
            git('add', '.')
            git('commit', '-m', 'baseline')
            old = git('rev-parse', 'HEAD')
            p = repo / 'run.py'
            p.write_text('fixture runner')
            with self.assertRaisesRegex(ValueError, 'does not contain current'):
                renderer.validate_revision(old, repo)
            git('add', '.')
            git('commit', '-m', 'integration fixture')
            current = git('rev-parse', 'HEAD')
            renderer.validate_revision(current, repo)
            p.write_text('changed runner')
            with self.assertRaisesRegex(ValueError, 'does not contain current'):
                renderer.validate_revision(current, repo)
        with self.assertRaisesRegex(ValueError, 'full 40-character'):
            renderer.validate_revision('main')

    def test_resolve_adapter_dir_uses_cli_or_env_and_validates_host_config(self):
        with tempfile.TemporaryDirectory() as d:
            fake_agents = Path(d) / 'agents'
            (fake_agents / 'penguin_agent').mkdir(parents=True)
            (fake_agents / 'penguin_agent' / 'host_config.py').write_text('# fixture\n')
            self.assertEqual(resolve_adapter_dir(fake_agents, {}), fake_agents.resolve())
            self.assertEqual(resolve_adapter_dir(None, {'ADAPTER_DIR': str(fake_agents)}), fake_agents.resolve())
            with self.assertRaisesRegex(ValueError, 'ADAPTER_DIR'):
                resolve_adapter_dir(Path(d) / 'missing', {})

    def test_plan_requires_unmodified_prepared_files_and_unique_volumes(self):
        with tempfile.TemporaryDirectory() as d:
            prepared = Path(d) / 'prepared'
            prepared.mkdir()
            (prepared / 'sentinel').write_text('fixture')
            (prepared / 'prepared.json').write_text(json.dumps(dict(
                upstream_commit=UPSTREAM_COMMIT,
                files=file_hashes(prepared),
                protocol='standard',
                num_hours=10,
            )))
            result = plans(prepared, 'example/test', 'test-run', [], Path(d) / 'jobs')
            self.assertEqual(len(result), 24)
            self.assertEqual(len({r['volume'] for r in result}), 24)
            self.assertTrue(all(len(r['volume']) <= 64 for r in result))
            self.assertTrue(all(Path(r['config']['jobs_dir']).is_absolute() for r in result))
            with self.assertRaises(ValueError):
                plans(prepared, 'example/test', '../bad', [], Path(d))
            with self.assertRaises(ValueError):
                plans(prepared, 'example/test', 'test', ['unknown'], Path(d))
            (prepared / 'sentinel').write_text('changed')
            with self.assertRaises(ValueError):
                validate_prepared(prepared)


if __name__ == '__main__':
    unittest.main()
