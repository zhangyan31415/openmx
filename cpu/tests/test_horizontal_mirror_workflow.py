"""Metadata-only ordinary input/bootstrap/CLI and polar/axial export coverage."""
from pathlib import Path
import contextlib
import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from test_horizontal_mirror_groups import CPU, api, err, fixture, load, m, spin_reference


def inputs(root, kind, *, automatic=False, operations_file=False):
    root = Path(root)
    inp, meta, checked = fixture(root, kind, orbit=True, shifted=True, shells='s1p1')
    data = root/'data/PAO'
    data.mkdir(parents=True)
    (data/'X7.0.pao').write_text('radial.cutoff.pao 7.0\n')
    text = 'DATA.PATH '+str(data.parent)+'\nscf.ElectronicTemperature 300\n'+inp.read_text()
    if not automatic:
        text += 'scf.Symmetry.Mode User\nscf.Symmetry.PointGroup '+kind+'\n'
    if operations_file:
        operations = root/'operations.json'
        operations.write_text(json.dumps({'operations': [{'W': o['W'], 't': o['t']} for o in checked['operations']]}))
        text += 'scf.Symmetry.OperationsFile '+str(operations)+'\n'
    inp.write_text(text+'HS.fileout off\n')
    soc = root/'soc.dat'
    soc.write_text(text.replace('scf.SpinPolarization off', 'scf.SpinPolarization NC\nscf.SpinOrbit.Coupling on\nscf.restart C2N\nscf.restart.filename horizontal_mirror_test')
                  .replace('scf.maxIter 100', 'scf.maxIter 1')+'HS.fileout on\n')
    return inp, soc


def read_export(path):
    with Path(path).open('rb') as f:
        header = struct.unpack('<8i', f.read(32))
        _, version, nat, n, nops, nspecies, _, _ = header
        f.read(72+nat*24+nat*4)
        counts = np.frombuffer(f.read(nspecies*4), '<i4')
        operations = []
        for _ in range(nops):
            w = np.frombuffer(f.read(36), '<i4').reshape(3, 3)
            perm = np.frombuffer(f.read(nat*4), '<i4')
            images = np.frombuffer(f.read(nat*12), '<i4').reshape(nat, 3)
            angular = [np.frombuffer(f.read(count*count*8), '<f8').reshape(count, count) for count in counts]
            operations.append(dict(W=w, perm=perm, images=images, angular=angular))
        if version == 3:
            packed = np.frombuffer(f.read(nops*8*8), '<f8').reshape(nops, 2, 2, 2)
            for op, u in zip(operations, packed):
                op['spin'] = u[..., 0]+1j*u[..., 1]
        if f.read():
            raise AssertionError('export map contains unexpected trailing bytes')
    return header, operations


class HorizontalMirrorWorkflow(unittest.TestCase):
    def check_maps(self, prepared, kind):
        count = {'C2h': 4, 'D2h': 8, 'D3h': 12}[kind]
        self.assertEqual(prepared['selected_group'], kind)
        self.assertEqual(prepared['NSOC_basis_version'], 2)
        self.assertEqual(prepared['SOC_route'], 'generic')
        self.assertEqual(prepared['SOC_export_policy'], 'symmetrize')
        selected = json.loads(Path(prepared['files']['selected_symmetry']).read_text())['selected']
        self.assertEqual(len(selected['operations']), count)
        soc = json.loads(Path(prepared['files']['soc_metadata']).read_text())
        self.assertEqual(soc['binary_version'], 2)
        self.assertEqual(len(soc['operations']), count)
        keys = {tuple(np.asarray(op['W']).ravel()): op for op in soc['operations']}
        species = list(m.detector.parse_openmx(Path(soc['input']))['species_basis'].values())
        for filename, version in [('realspace_map', 1), ('soc_native_map', 3)]:
            header, operations = read_export(prepared['files'][filename])
            self.assertEqual(header[1], version)
            self.assertEqual(header[4], count)
            self.assertEqual({tuple(op['W'].ravel()) for op in operations}, set(keys))
            for op in operations:
                reference = keys[tuple(op['W'].ravel())]
                self.assertTrue(np.array_equal(op['perm'], reference['atom_permutation']))
                self.assertTrue(np.array_equal(op['images'], reference['image_shift']))
                r = np.asarray(reference['R_cart_orthogonal'])
                for spec, angular in zip(species, op['angular']):
                    expected = m.detector._orbital_rotation_block(spec, r).real
                    self.assertLess(err(angular-expected), 3e-12)
                if version == 3:
                    spin = spin_reference(r)
                    self.assertLess(min(err(op['spin']-spin), err(op['spin']+spin)), 2e-12)
                    if abs(np.linalg.det(r)+1) < 1e-10 and abs(np.trace(r)-1) < 1e-10:
                        self.assertLess(err(op['spin']@op['spin']+np.eye(2)), 2e-12)
        self.assertEqual(prepared['SOC_environment_additions']['OPENMX_CPU_GSOC'], '1')
        self.assertEqual(prepared['SOC_environment_additions']['OPENMX_CPU_GSOC_EXPORT_SYMMETRIZE'], '1')

    def test_input_api_accepts_new_user_groups_case_insensitively(self):
        for kind in ('C2h', 'D2h', 'D3h'):
            request = api.request({'scf.symmetry': 'on', 'scf.symmetry.mode': 'user',
                                   'scf.symmetry.pointgroup': kind.swapcase()})
            self.assertEqual(request['group'], kind)
            self.assertEqual(request['mode'], 'user')

    def test_ordinary_bootstrap_selects_and_exports_every_operation(self):
        boot = load('horizontal_bootstrap', CPU/'geometry/bootstrap.py')
        for kind in ('C2h', 'D2h', 'D3h'):
            for stage in ('nsoc', 'soc'):
                with self.subTest(group=kind, stage=stage), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                    root = Path(tmp)
                    nsoc, soc = inputs(root, kind, operations_file=True)
                    inp = nsoc if stage == 'nsoc' else soc
                    before = inp.read_bytes()
                    out = root/'private'
                    out.mkdir()
                    result = boot.bootstrap(inp, out, stage, out/'environment.txt', runtime_cwd=root)
                    self.assertEqual(result['selected_group'], kind)
                    self.assertEqual(result['environment']['OPENMX_CPU_INPUT_SYMMETRY_GROUP'], kind)
                    self.assertEqual(inp.read_bytes(), before)
                    prepared = json.loads((out/'metadata/PREPARED.json').read_text())
                    self.check_maps(prepared, kind)

    def test_auto_input_prioritizes_largest_supported_horizontal_group(self):
        boot = load('horizontal_auto_bootstrap', CPU/'geometry/bootstrap.py')
        for kind in ('C2h', 'D2h', 'D3h'):
            with self.subTest(group=kind), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                inp, _ = inputs(root, kind, automatic=True)
                before = hashlib.sha256(inp.read_bytes()).hexdigest()
                out = root/'auto'
                out.mkdir()
                result = boot.bootstrap(inp, out, 'nsoc', out/'environment.txt', runtime_cwd=root)
                self.assertEqual(result['selected_group'], kind)
                self.assertEqual(result['environment']['OPENMX_CPU_INPUT_SYMMETRY_MODE'], 'auto')
                self.assertEqual(hashlib.sha256(inp.read_bytes()).hexdigest(), before)
                self.check_maps(json.loads((out/'metadata/PREPARED.json').read_text()), kind)

    def test_workflow_cli_accepts_new_groups(self):
        for kind in ('C2h', 'D2h', 'D3h'):
            with self.subTest(group=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                nsoc, soc = inputs(root, kind)
                nsoc.write_text(nsoc.read_text().replace('HS.fileout off', 'HS.fileout on'))
                result = subprocess.run([sys.executable, str(CPU/'tools/workflow.py'), 'prepare',
                                         '--nsoc-input', str(nsoc), '--soc-input', str(soc),
                                         '--output', str(root/'cli'), '--group', kind],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                prepared = json.loads((root/'cli/PREPARED.json').read_text())
                self.assertEqual(prepared['selected_group'], kind)
                self.assertEqual(prepared['NSOC_basis_version'], 2)
                self.assertEqual(prepared['SOC_route'], 'generic')
                selected = json.loads(Path(prepared['files']['selected_symmetry']).read_text())
                self.assertEqual(len(selected['selected']['operations']), {'C2h': 4, 'D2h': 8, 'D3h': 12}[kind])


if __name__ == '__main__':
    unittest.main()
