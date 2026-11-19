"""Ordinary symmetry input selects qualified SOC memory paths automatically."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_bootstrap import helper


GENERIC_GROUPS = ('C2', 'D2', 'C3', 'D3', 'C3h', 'Cs', 'Ci',
                  'C4', 'D4', 'C6', 'D6', 'C2h', 'D2h', 'D3h')
UNQUALIFIED = (
    {'scf.mixing.type': 'simple'},
    {'scf.mixing.type': 'rmm-diisk'},
    {'scf.spinpolarization': 'off', 'scf.spinorbit.coupling': 'off',
     'scf.restart': 'off', 'scf.maxiter': '50'},
    {'scf.maxiter': '2'}, {'scf.restart': 'off'},
    {'scf.eigenvaluesolver': 'Band'}, {'scf.kgrid': '2 1 1'},
    {'md.type': 'opt'}, {'orbitalopt.method': 'on'},
    {'scf.mixing.startpulay': '2'}, {'level.of.fileout': '2'},
    {'scf.proexpn.vna': 'off'}, {'scf.electric.field': '0 0 0.01'},
) + tuple({key: 'on'} for key in (
    'band.dispersion', 'scf.stress.tensor', 'scf.mixing.control.temp',
    'scf.hubbard.u', 'scf.constraint.nc.spin', 'scf.nc.zeeman.spin',
    'scf.nc.zeeman.orbital', 'scf.core.hole', 'xmcd.calc', 'partial.charge',
    'cddf.start', 'lnao.calc.flag', 'lnbo.calc.flag', 'nbo.switch',
    'voronoi.charge', 'voronoi.orbital.moment', 'dos.fileout', 'dosgauss.fileout',
    'lno.flag', 'cwf.calc', 'mo.fileout', 'xanes.calc', 'xanes.gs.fileout',
    'dm.export', 'wannier.func.calc', 'wannier90.fileout',
    'population.analysis.ao.wanniers', 'unfolding.electronic.band',
    'scf.polarization.abc', 'calc.abc.flag', 'cwf.fileout.flag',
    'nho.fileout', 'nbo.fileout',
))


class SOCMemoryDefault(unittest.TestCase):
    def setup_case(self, group='D3', route='legacy'):
        m = helper()
        api = m.module('soc_memory_default_api', m.CPU/'tools/input_symmetry.py')
        q = api.request({'scf.symmetry': 'on'})
        prepared = {'selected_group': group, 'SOC_route': route,
                    'NSOC_environment_additions': {}, 'SOC_environment_additions': {}}
        values = {'scf.eigenvaluesolver': 'Cluster', 'scf.eigen.lib': 'elpa2',
                  'scf.mixing.type': 'rmm-diis', 'scf.mixing.history': '30',
                  'scf.mixing.startpulay': '15', 'scf.spinpolarization': 'nc',
                  'scf.spinorbit.coupling': 'on', 'scf.restart': 'c2n',
                  'scf.maxiter': '1'}
        return m, api, q, prepared, values

    def run_policy(self, group='D3', route='legacy', extra=None, threads=1,
                   environ=None, additions=None):
        m, api, q, p, v = self.setup_case(group, route)
        v.update(extra or {})
        p['SOC_environment_additions'].update(additions or {})
        with patch.dict(m.os.environ, environ or {}, clear=True):
            env = m.profiles(p, q, api, threads=threads, values=v)['soc']
        return env, p

    def assert_primary_on(self, env, prepared, provider):
        for key, value in [('SOC_MEMORY', '1'), ('VNA_FORCE_STREAM', '2'),
                           ('VNA_SHARED', '1'), ('VNA_RAW0', '1')]:
            self.assertEqual(env.get('OPENMX_CPU_'+key), value, key)
        policy = prepared['SOC_memory_policy']
        self.assertTrue(policy['enabled'])
        self.assertTrue(policy['eligible'])
        self.assertEqual(policy['selection'], 'automatic')
        self.assertEqual(policy['coefficient_provider'], provider)

    def test_validated_d3_and_c3_specialized_profiles_are_unchanged(self):
        for group in ('D3', 'C3'):
            with self.subTest(group=group):
                env, p = self.run_policy(group)
                self.assert_primary_on(env, p, 'c3')
                for key in ('LOCAL_HS', 'LOCAL_OLP', 'OWNER_SPARSE',
                            'FORCE_DM_SHARED', 'DM_SORT', 'DM_TRIM', 'DM_CYCLIC'):
                    self.assertEqual(env['OPENMX_CPU_'+key], '1')
                self.assertEqual(env['OPENMX_CPU_GSOC'], '0')

    def test_all_generic_groups_share_the_provider_memory_policy(self):
        # Preparation still validates each group's geometry/basis separately.
        # This test covers the profile policy, not native numerical acceptance.
        for group in GENERIC_GROUPS:
            with self.subTest(group=group):
                env, p = self.run_policy(group, 'generic')
                self.assert_primary_on(env, p, 'gsoc')
                self.assertEqual(env['OPENMX_CPU_GSOC_COMPACT'], '1')
                self.assertEqual(env['OPENMX_CPU_SOC_COMPACT'], '0')

    def test_primary_gsoc_policy_does_not_enable_unqualified_extras(self):
        for group in GENERIC_GROUPS:
            env, p = self.run_policy(group, 'generic')
            for key in ('LOCAL_HS', 'LOCAL_OLP', 'OWNER_SPARSE',
                        'FORCE_DM_SHARED', 'DM_SORT', 'DM_TRIM', 'DM_CYCLIC'):
                self.assertEqual(env['OPENMX_CPU_'+key], '0', (group, key))
            for key in ('GRID_SHARED', 'GRID_FIELDS_SHARED', 'ONESTEP_HISTORY',
                        'DM_BLAS3'):
                self.assertEqual(env['OPENMX_CPU_'+key], '1', (group, key))

    def test_eligibility_uses_effective_capabilities_not_route_labels(self):
        m, _, _, _, values = self.setup_case()
        env, _ = self.run_policy('D2', 'generic')
        for key, value in [('GSOC_COMPACT', '0'), ('GSOC', '0'), ('SOC_COMPACT', '1'),
                           ('DM_BLAS3', '0'), ('GRID_SHARED', '0')]:
            with self.subTest(key=key), patch.dict(m.os.environ, {}, clear=True):
                enabled, reason = m.soc_memory_eligibility(
                    {**env, 'OPENMX_CPU_'+key: value}, values, 1)
                self.assertFalse(enabled)
                self.assertTrue(reason)
        env, p = self.run_policy('D2', 'generic',
                                additions={'OPENMX_CPU_GSOC_COMPACT': '0'})
        self.assertEqual(env['OPENMX_CPU_SOC_MEMORY'], '0')
        self.assertIsNone(p['SOC_memory_policy']['coefficient_provider'])

    def test_unqualified_paths_do_not_silently_activate(self):
        for group, route in (('C3', 'legacy'), ('C3h', 'generic')):
            cases = [{'extra': value} for value in UNQUALIFIED] + [{'threads': 2}]
            for case in cases:
                with self.subTest(group=group, case=case):
                    env, p = self.run_policy(group, route, **case)
                    self.assertEqual(env.get('OPENMX_CPU_SOC_MEMORY'), '0')
                    self.assertEqual(env.get('OPENMX_CPU_VNA_FORCE_STREAM'), '0')
                    self.assertFalse(p['SOC_memory_policy']['enabled'])
                    self.assertTrue(p['SOC_memory_policy']['reason'])

    def test_explicit_disable_is_retained_for_diagnostics(self):
        for group, route in (('D3', 'legacy'), ('D3h', 'generic')):
            env, p = self.run_policy(group, route, environ={
                'OPENMX_CPU_SOC_MEMORY': '0', 'OPENMX_CPU_VNA_FORCE_STREAM': '2'})
            self.assertEqual(env['OPENMX_CPU_SOC_MEMORY'], '0')
            self.assertEqual(env['OPENMX_CPU_VNA_FORCE_STREAM'], '0')
            self.assertEqual(p['SOC_memory_policy']['selection'], 'explicit')

    def test_automatic_and_explicit_on_select_identical_numerical_flags(self):
        for group, route in (('D3', 'legacy'), ('D2h', 'generic')):
            automatic, _ = self.run_policy(group, route)
            explicit, _ = self.run_policy(group, route, environ={
                'OPENMX_CPU_SOC_MEMORY': '1', 'OPENMX_CPU_VNA_FORCE_STREAM': '2'})
            self.assertEqual(automatic, explicit)

    def test_explicit_stream_modes_are_respected(self):
        for mode in ('0', '1', '2'):
            env, p = self.run_policy('Cs', 'generic', environ={
                'OPENMX_CPU_VNA_FORCE_STREAM': mode})
            self.assertEqual(env['OPENMX_CPU_SOC_MEMORY'], '1')
            self.assertEqual(env['OPENMX_CPU_VNA_FORCE_STREAM'], mode)
            self.assertEqual(p['SOC_memory_policy']['stream_mode'], int(mode))

    def test_stream_override_cannot_bypass_scope_or_missing_provider(self):
        cases = [{'threads': 2}, {'extra': {'band.dispersion': 'on'}},
                 {'extra': {'scf.mixing.startpulay': '2'}},
                 {'additions': {'OPENMX_CPU_GSOC_COMPACT': '0'}}]
        for case in cases:
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, 'eligible compact'):
                self.run_policy('D2', 'generic', environ={
                    'OPENMX_CPU_SOC_MEMORY': '1', 'OPENMX_CPU_VNA_FORCE_STREAM': '2'}, **case)

    def test_invalid_override_is_not_ignored(self):
        for setting in [{'OPENMX_CPU_SOC_MEMORY': '2'}, {'OPENMX_CPU_VNA_FORCE_STREAM': '3'}]:
            with self.assertRaises(ValueError):
                self.run_policy(environ=setting)

    def test_bootstrap_reports_the_automatic_policy(self):
        from test_usability import Usability
        m = helper()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(m.os.environ, {}, clear=True):
            root = Path(tmp)
            inp, out = Usability().fixture(root)
            result = m.bootstrap(inp, out, 'soc', out/'environment.txt', runtime_cwd=root)
            self.assertTrue(result['SOC_memory_policy']['enabled'])
            self.assertEqual(result['SOC_memory_policy']['selection'], 'automatic')
            report = (out/'symmetry-report.txt').read_text()
            for line in ['SOC memory policy', 'automatic on', 'VNA streaming mode',
                         'Memory policy reason']:
                self.assertIn(line, report)
            saved = json.loads((out/'BOOTSTRAP.json').read_text())
            self.assertEqual(saved['SOC_memory_policy'], result['SOC_memory_policy'])


if __name__ == '__main__':
    unittest.main()
