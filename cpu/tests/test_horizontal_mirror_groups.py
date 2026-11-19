"""Full C2h/D2h/D3h: polar AO, axial spin, joint sectors and H C = S C e.

Dense matrices below are deliberately SMALL test references. Production basis
construction must stay orbit/shell local and write sparse CSC columns.
"""
from pathlib import Path
import contextlib
import copy
import importlib.util
import io
import json
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import block_diag, eigh
from scipy.spatial.transform import Rotation

CPU = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


m = load('horizontal_spinor', CPU/'geometry/prepare_soc_basis.py')
prep = load('horizontal_prepare', CPU/'geometry/prepare.py')
api = load('horizontal_input', CPU/'tools/input_symmetry.py')
METRICS = []


def err(value):
    return float(np.max(np.abs(value), initial=0.))


def spin_reference(polar):
    """Independent quaternion -> SU2 reference, with the documented pi sign."""
    q = Rotation.from_matrix(np.linalg.det(polar)*polar).as_quat()
    if abs(q[3]) < 1e-12:
        if q[int(np.argmax(abs(q[:3])))] < 0:
            q = -q
    elif q[3] < 0:
        q = -q
    x, y, z, w = q
    return np.array([[w-1j*z, -y-1j*x], [y-1j*x, w+1j*z]])


def spatial_fixture(kind, vertical=False):
    if '3' in kind:
        cell = np.array([[5., 0, 0], [-2.5, 5*np.sqrt(3)/2, 0], [0, 0, 9.]])
        r = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], int)
        b = np.array([[1, -1, 0], [0, -1, 0], [0, 0, -1]], int)
        order = 3
    else:
        cell = np.array([[5., 0, 0], [1.1 if kind == 'C2h' else 0., 6., 0], [0, 0, 9.]])
        r = np.diag([-1, -1, 1])
        b = np.diag([1, -1, -1])
        order = 2
    h = np.diag([1, 1, -1])
    ops = [np.linalg.matrix_power(r, k) for k in range(order)]
    if kind.startswith('D'):
        ops += [b@v for v in ops]
    if vertical:
        # Cnv, not Cnh: a mirror containing, rather than reversing, the axis.
        h = b@h
        if order == 2:
            cell = np.diag([5., 6., 9.])
    ops += [h@v for v in ops]
    return cell, ops


def fixture(root, kind, *, orbit=False, rotated=False, shifted=False,
            shells='s1p1d1f1', copies=1, vertical=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cell, ops = spatial_fixture(kind, vertical)
    if rotated:
        cell = cell@Rotation.from_rotvec([.31, -.23, .19]).as_matrix().T
    origin = np.array([.09, .16, .23]) if shifted else np.zeros(3)
    translations = [np.mod(origin-w@origin, 1.) for w in ops]
    points = []
    for copy_index in range(copies):
        seed = np.array([.137+.057*copy_index, .271+.019*copy_index, .173+.041*copy_index])
        points += [np.mod(w@seed+t, 1.) for w, t in zip(ops, translations)] if orbit else [origin]
    text = """System.Name horizontal_mirror_test
scf.Symmetry on
scf.EigenvalueSolver Cluster
scf.eigen.lib elpa2
scf.Mixing.Type RMM-DIIS
scf.Mixing.History 30
scf.Mixing.StartPulay 15
scf.XcType GGA-PBE
scf.energycutoff 150
scf.criterion 1e-6
scf.maxIter 100
scf.SpinPolarization off
Species.Number 1
<Definition.of.Atomic.Species
X X7.0-""" + shells + """ X_PBE19
Definition.of.Atomic.Species>
Atoms.Number """ + str(len(points)) + """
Atoms.SpeciesAndCoordinates.Unit FRAC
<Atoms.SpeciesAndCoordinates
""" + ''.join(str(i+1)+' X '+' '.join(map(str, p))+' 0.5 0.5\n'
              for i, p in enumerate(points)) + """Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit Ang
<Atoms.UnitVectors
""" + ''.join(' '.join(map(str, row))+'\n' for row in cell) + """Atoms.UnitVectors>
"""
    inp = root/'input.dat'
    inp.write_text(text)
    structure = m.detector.parse_openmx(inp)
    checked = m.detector._build_operation_set(structure, ops, translations, 1e-6, 1.)
    if not checked.get('valid'):
        raise AssertionError(checked)
    meta = root/'symmetry.json'
    meta.write_text(json.dumps({'selected': checked}))
    return inp, meta, checked


def read_gsoc(path):
    with Path(path).open('rb') as f:
        header = struct.unpack('<6iq', f.read(32))
        _, version, nat, n, nsec, nops, nnz = header
        sizes = np.frombuffer(f.read(nsec*4), '<i4').tolist()
        dtype = np.frombuffer(f.read(nsec*4), '<i4').tolist()
        partners = np.frombuffer(f.read(nsec*4), '<i4').tolist()
        f.read(72+nat*8+nops*(96+nat*4))
        ptr = np.frombuffer(f.read((2*n+1)*8), '<i8')
        rows = np.frombuffer(f.read(nnz*4), '<i4')
        vals = np.frombuffer(f.read(nnz*16), '<c16')
        if f.read():
            raise AssertionError('unexpected GSOC trailing bytes')
    u = np.zeros((2*n, 2*n), complex)
    for j in range(2*n):
        u[rows[ptr[j]:ptr[j+1]], j] = vals[ptr[j]:ptr[j+1]]
    return u, sizes, dtype, partners, version


def read_nsym(path):
    with Path(path).open('rb') as f:
        header = struct.unpack('<9i', f.read(36))
        _, version, nat, n, nsec = header[:5]
        sizes = list(header[5:5+min(4, nsec)])
        if nsec > 4:
            sizes += np.frombuffer(f.read((nsec-4)*4), '<i4').tolist()
        nnz = struct.unpack('<q', f.read(8))[0]
        f.read(nat*8+120)
        ptr = np.frombuffer(f.read((n+1)*8), '<i8')
        rows = np.frombuffer(f.read(nnz*4), '<i4')
        vals = np.frombuffer(f.read(nnz*8), '<f8')
        if f.read():
            raise AssertionError('unexpected NSYM trailing bytes')
    u = np.zeros((n, n))
    for j in range(n):
        u[rows[ptr[j]:ptr[j+1]], j] = vals[ptr[j]:ptr[j+1]]
    return u, sizes, version


def reference_representations(inp, operations):
    """Use the physical cell, independent atom mapping and quaternion spin."""
    structure = m.detector.parse_openmx(inp)
    shells, offsets, n = m.nsoc._atom_offsets(structure)
    cell = np.asarray(structure['cell'])
    frac = np.asarray(structure['frac'])
    provider = m.detector._load_orbital_rotation_provider()
    scalar, spinor = [], []
    for op in operations:
        w, translation = np.asarray(op['W']), np.asarray(op['t'])
        r = cell.T@w@np.linalg.inv(cell.T)
        orbital = np.zeros((n, n))
        for atom, species in enumerate(structure['species']):
            delta = w@frac[atom]+translation-frac
            delta -= np.rint(delta)
            distances = np.linalg.norm(delta@cell, axis=1)
            target = int(np.argmin(distances))
            if distances[target] > 1e-9 or target != op['atom_permutation'][atom]:
                raise AssertionError('reference atom mapping disagrees with the metadata')
            blocks = []
            for shell, count in shells[species]:
                angular = provider(shell, r).real
                if shell == 'p' and err(angular-r) > 2e-12:
                    raise AssertionError('p AO must transform as a POLAR vector')
                blocks += [angular]*count
            orbital[offsets[target]:offsets[target+1], offsets[atom]:offsets[atom+1]] = block_diag(*blocks)
        scalar.append(orbital)
        spinor.append(np.kron(spin_reference(r), orbital))
    return scalar, spinor


def random_operators(reps, seed, tr=None):
    n = reps[0].shape[0]
    rng = np.random.default_rng(seed)
    def project(x):
        x = (x+x.conj().T)*.5
        if tr is not None:
            x = (x+tr@x.conj()@tr.conj().T)*.5
        return sum(g@x@g.conj().T for g in reps)/len(reps)
    def random():
        x = rng.normal(size=(n, n))
        return x if tr is None else x+1j*rng.normal(size=(n, n))
    h = project(random())
    z = random()
    s = project(z@z.conj().T/n)+.4*np.eye(n)
    return h, s


class HorizontalMirrorGroups(unittest.TestCase):
    def check_spectrum(self, u, sizes, h, s, reps, *, dtype=None, partners=None):
        n = h.shape[0]
        self.assertEqual(sum(sizes), n)
        basis_orthogonality = err(u.conj().T@u-np.eye(n))
        self.assertLess(basis_orthogonality, 2e-11)
        minimum_s = float(eigh(s, eigvals_only=True)[0])
        self.assertGreater(minimum_s, .39)
        self.assertGreater(err(s-np.eye(n)), .01)
        covariance = max(max(err(g@h@g.conj().T-h), err(g@s@g.conj().T-s)) for g in reps)
        self.assertLess(covariance, 2e-11)
        hermiticity = max(err(h-h.conj().T), err(s-s.conj().T))
        self.assertLess(hermiticity, 2e-12)
        direct = eigh(h, s, eigvals_only=True)
        dtype = dtype if dtype is not None else [1]*len(sizes)
        partners = partners if partners is not None else [-1]*len(sizes)
        cuts = np.r_[0, np.cumsum(sizes)]
        qs = [u[:, cuts[k]:cuts[k+1]] for k in range(len(sizes))]
        blockmask = np.ones((n, n), bool)
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            blockmask[lo:hi, lo:hi] = False
        offblock = max(err((u.conj().T@h@u)[blockmask]), err((u.conj().T@s@u)[blockmask]))
        self.assertLess(offblock, 3e-11)
        saved, energies, vectors = {}, [], []
        real_error = 0.
        partner_error = 0.
        max_imaginary = 0.
        for k, q in enumerate(qs):
            hh, ss = q.conj().T@h@q, q.conj().T@s@q
            max_imaginary = max(max_imaginary, err(hh.imag), err(ss.imag))
            if dtype[k] == 1:
                real_error = max(real_error, err(hh.imag), err(ss.imag))
                self.assertLess(real_error, 3e-11)
            source = partners[k]
            if source < 0:
                e, c = eigh(hh.real if dtype[k] == 1 else hh, ss.real if dtype[k] == 1 else ss)
                saved[k] = e, c, hh, ss
            else:
                e, c, source_h, source_s = saved[source]
                c = c.conj()
                partner_error = max(partner_error, err(hh-source_h.conj()), err(ss-source_s.conj()),
                                    err(e-eigh(hh, ss, eigvals_only=True)))
                self.assertLess(partner_error, 3e-11)
                tr = np.kron(np.array([[0., 1.], [-1., 0.]]), np.eye(n//2))
                self.assertLess(err(q-tr@qs[source].conj()), 2e-11)
            energies.extend(e)
            vectors.append(q@c)
        e = np.asarray(energies)
        c = np.column_stack(vectors)
        eigen_error = err(np.sort(e)-direct)
        residual = err(h@c-(s@c)*e)
        sorth = err(c.conj().T@s@c-np.eye(n))
        self.assertLess(eigen_error, 3e-11)
        self.assertLess(residual, 4e-11)
        self.assertLess(sorth, 3e-11)
        occupations = 1/(1+np.exp(e))
        density = (c*occupations)@c.conj().T
        trace_error = float(abs(np.trace(density@s)-occupations.sum()))
        self.assertLess(trace_error, 6e-11)
        self.assertLess(err(density-density.conj().T), 2e-12)
        return dict(states=n, min_S=minimum_s, covariance=covariance,
                    Hermiticity_error=hermiticity, basis_orthogonality_error=basis_orthogonality,
                    offblock=offblock, generalized_spectrum_error=eigen_error,
                    eigenpair_residual=residual, S_orthogonality_error=sorth,
                    partner_error=partner_error, real_gauge_error=real_error,
                    trace_DS_error=trace_error, max_reduced_imaginary=max_imaginary)

    def physical(self, kind):
        for orbit in (False, True):
            with self.subTest(kind=kind, orbit=orbit), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inp, meta, checked = fixture(root, kind, orbit=orbit, rotated=orbit,
                                             shifted=orbit, shells='s2p1d1f1' if not orbit else 's1p1d1')
                path = root/'spinor.gsoc'
                info = m.build(inp, meta, path, group=kind)
                u, sizes, dtype, partners, version = read_gsoc(path)
                self.assertEqual(version, 2)
                self.assertEqual(len(info['operations']), {'C2h': 4, 'D2h': 8, 'D3h': 12}[kind])
                self.assertTrue(info['full_point_group_reduction'])
                self.assertEqual(sizes, info['sector_sizes'])
                self.assertEqual(dtype, [2 if kind == 'C2h' else 1]*len(sizes))
                self.assertEqual(partners, info['partner'])
                self.assertEqual(len(sizes), 6 if kind == 'D3h' else 4)
                self.assertEqual(sum(sizes[k] for k, p in enumerate(partners) if p < 0), info['N_scalar'])
                scalar, reps = reference_representations(inp, info['operations'])
                n = info['N_scalar']
                tr = np.kron(np.array([[0., 1.], [-1., 0.]]), np.eye(n))
                self.assertLess(err(tr@tr.conj()+np.eye(2*n)), 1e-15)
                for g in reps:
                    self.assertLess(err(g@tr-tr@g.conj()), 2e-12)
                r, h = reps[1], reps[info['horizontal_mirror_operation']]
                self.assertLess(err(h@h+np.eye(2*n)), 3e-12)
                self.assertLess(err(r@h-h@r), 3e-12)
                cuts = np.r_[0, np.cumsum(sizes)]
                qs = [u[:, cuts[k]:cuts[k+1]] for k in range(len(sizes))]
                phases = [complex(*z) for z in info['sector_phases']]
                mirrors = [complex(*z) for z in info['sector_mirror_phases']]
                for k, q in enumerate(qs):
                    self.assertLess(err(r@q-phases[k]*q), 3e-12)
                    self.assertLess(err(h@q-mirrors[k]*q), 3e-12)
                    # Nonabelian operations may exchange the joint sectors.
                    for g in reps:
                        self.assertLess(min(err(g@q-target@(target.conj().T@g@q)) for target in qs), 3e-12)
                    if kind != 'C2h':
                        b = reps[info['perpendicular_operation']]
                        self.assertLess(err(b@tr@q.conj()-q), 3e-12)
                if kind == 'D3h':
                    special = [k for k, z in enumerate(phases) if abs(z+1) < 1e-12]
                    self.assertEqual(len(special), 2)
                    source = next(k for k in special if partners[k] < 0)
                    target = next(k for k in special if partners[k] == source)
                    self.assertEqual(mirrors[source], 1j)
                    self.assertEqual(mirrors[target], -1j)
                    pr = (np.eye(2*n)-r+r@r)/3
                    ph = (np.eye(2*n)-1j*h)/2
                    rank = int(np.count_nonzero(eigh((pr@ph+(pr@ph).conj().T)/2, eigvals_only=True) > .5))
                    self.assertEqual(sizes[source], rank, 'retain the full joint -1,+i sector')
                    self.assertEqual(sizes[target], rank, 'its distinct mirror partner is full too')
                hamiltonian, overlap = random_operators(reps, 118+len(reps), tr)
                self.assertLess(err(hamiltonian-tr@hamiltonian.conj()@tr.conj().T), 3e-12)
                self.assertLess(err(overlap-tr@overlap.conj()@tr.conj().T), 3e-12)
                result = self.check_spectrum(u, sizes, hamiltonian, overlap, reps, dtype=dtype, partners=partners)
                full = eigh(hamiltonian, overlap, eigvals_only=True)
                self.assertLess(err(full[::2]-full[1::2]), 3e-11)
                if kind == 'C2h':
                    self.assertGreater(result['max_reduced_imaginary'], 1e-4, 'C2h is not automatically real')
                with contextlib.redirect_stdout(io.StringIO()):
                    scalar_info = m.nsoc.build(inp, meta, root/'scalar.nsym')
                v, scalar_sizes, scalar_version = read_nsym(root/'scalar.nsym')
                self.assertEqual(scalar_version, 2)
                self.assertEqual(scalar_info['sector_sizes'], scalar_sizes)
                if orbit:
                    self.assertEqual(len(scalar_sizes), {'C2h': 4, 'D2h': 8, 'D3h': 6}[kind])
                hh, ss = random_operators(scalar, 991+len(scalar))
                scalar_result = self.check_spectrum(v, scalar_sizes, hh, ss, scalar)
                for lo, hi in zip(np.r_[0, np.cumsum(scalar_sizes)][:-1], np.cumsum(scalar_sizes)):
                    q = v[:, lo:hi]
                    for g in scalar:
                        self.assertLess(err(g@q-q@(q.T@g@q)), 2e-11)
                METRICS.append(dict(group=kind, orbit=orbit, rotated=orbit, shifted=orbit,
                                    operation_count=len(reps), spinor_sizes=sizes, dtype=dtype,
                                    partners=partners, scalar_sizes=scalar_sizes,
                                    spinor_seed=118+len(reps), scalar_seed=991+len(scalar),
                                    source_input_text=inp.read_text(), source_symmetry=checked,
                                    spinor=result, scalar=scalar_result))

    def test_c2h_full_nonorthogonal_spectra(self):
        self.physical('C2h')

    def test_d2h_full_nonorthogonal_spectra(self):
        self.physical('D2h')

    def test_d3h_full_nonorthogonal_spectra_and_minus_one_sector(self):
        self.physical('D3h')

    def test_auto_largest_closed_group_and_explicit_subgroups(self):
        options = {'C2h': [('C2', 2), ('Cs', 2), ('Ci', 2)],
                   'D2h': [('D2', 4), ('C2h', 4), ('Cs', 2), ('Ci', 2)],
                   'D3h': [('D3', 6), ('C3h', 6), ('C3', 3), ('C2h', 4), ('Cs', 2)]}
        for kind, smaller in options.items():
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inp, meta, checked = fixture(root, kind, orbit=True, rotated=True, shifted=True)
                selected, ops = prep.select_subgroup(checked, 'auto', m)
                self.assertEqual(selected, kind)
                self.assertEqual(len(ops), len(checked['operations']))
                info = m.build(inp, meta, root/'auto.gsoc')
                self.assertEqual(info['selected_subgroup'], kind)
                for group, count in smaller:
                    if kind == 'D3h' and group == 'C2h':
                        # D3h has no inversion, so no C2h subgroup.
                        with self.assertRaises(ValueError):
                            prep.select_subgroup(checked, group, m)
                        continue
                    selected, operations = prep.select_subgroup(checked, group, m)
                    self.assertEqual(selected, group)
                    self.assertEqual(len(operations), count)
                    m.nsoc._group_tables(operations)

    def test_vertical_mirror_does_not_fake_a_horizontal_group(self):
        for group in ('C2h', 'C3h'):
            with self.subTest(group=group), tempfile.TemporaryDirectory() as tmp:
                _, _, checked = fixture(Path(tmp), group, vertical=True)
                with self.assertRaises(ValueError):
                    prep.select_subgroup(checked, group, m)
                if group == 'C3h':
                    with self.assertRaises(ValueError):
                        prep.select_subgroup(checked, 'D3h', m)
                self.assertEqual(prep.select_subgroup(checked, 'auto', m)[0], group[:2])

    def test_reject_wrong_mirror_lift_and_wrong_dnh_real_structure(self):
        r = np.kron(spin_reference(np.diag([-1., -1., 1.])), np.eye(2))
        with self.assertRaisesRegex(ValueError, 'mirror spin lift must square'):
            m.local_horizontal_basis(r, np.eye(4), 2)
        h = r.copy()
        with self.assertRaisesRegex(ValueError, 'invert BOTH'):
            m.local_horizontal_basis(-np.eye(4), h, 3, h)
        vertical = np.kron(spin_reference(np.diag([-1., 1., 1.])), np.eye(2))
        with self.assertRaisesRegex(ValueError, 'commute with the primary'):
            m.local_horizontal_basis(r, vertical, 2)
        with self.assertRaisesRegex(ValueError, 'time reversal'):
            m.local_horizontal_basis(r, 1j*np.eye(4), 2)

    def test_reject_bad_geometry_stale_maps_and_broken_closure(self):
        for corruption in ('geometry', 'permutation', 'image_shift', 'closure', 'duplicate'):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inp, meta, checked = fixture(root, 'D3h', orbit=True)
                bad = copy.deepcopy(checked)
                if corruption == 'geometry':
                    lines = inp.read_text().splitlines()
                    row = lines.index('<Atoms.SpeciesAndCoordinates')+1
                    tokens = lines[row].split()
                    tokens[2] = str(float(tokens[2])+.003)
                    lines[row] = ' '.join(tokens)
                    inp.write_text('\n'.join(lines)+'\n')
                elif corruption == 'permutation':
                    bad['operations'][1]['atom_permutation'] = bad['operations'][0]['atom_permutation']
                elif corruption == 'image_shift':
                    bad['operations'][1]['image_shift'][0][0] += 1
                elif corruption == 'closure':
                    bad['operations'].pop()
                else:
                    bad['operations'].append(copy.deepcopy(bad['operations'][1]))
                meta.write_text(json.dumps({'selected': bad}))
                with self.assertRaises(ValueError):
                    m.build(inp, meta, root/'bad.gsoc', group='D3h')
                self.assertFalse((root/'bad.gsoc').exists())

    def test_empty_joint_sectors_are_removed_without_losing_states(self):
        for kind in ('C2h', 'D2h', 'D3h'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inp, meta, checked = fixture(root, kind, shells='s1', rotated=True)
                info = m.build(inp, meta, root/'minimal.gsoc', group=kind)
                u, sizes, dtype, partners, version = read_gsoc(root/'minimal.gsoc')
                self.assertEqual(len(info['operations']), {'C2h': 4, 'D2h': 8, 'D3h': 12}[kind])
                self.assertEqual(sizes, [1, 1])
                self.assertEqual(partners, [-1, 0])
                self.assertEqual(sum(sizes), info['N_spinor'])
                _, reps = reference_representations(inp, info['operations'])
                tr = np.array([[0., 1.], [-1., 0.]])
                h, s = random_operators(reps, 123, tr)
                self.check_spectrum(u, sizes, h, s, reps, dtype=dtype, partners=partners)

    def test_production_construction_stays_orbit_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp, meta, checked = fixture(root, 'D3h', orbit=True, rotated=True, shells='s1p1d1', copies=2)
            n = 9*24
            original_eigh, original_zeros, original_eye = np.linalg.eigh, np.zeros, np.eye
            dimensions = []
            def local_eigh(a, *args, **kwargs):
                dimensions.append(a.shape[0])
                self.assertLess(a.shape[0], n, 'production diagonalized a global matrix')
                return original_eigh(a, *args, **kwargs)
            def local_zeros(shape, *args, **kwargs):
                if isinstance(shape, tuple) and len(shape) == 2:
                    self.assertFalse(shape[0] >= n and shape[1] >= n, 'production allocated a global dense matrix')
                return original_zeros(shape, *args, **kwargs)
            def local_eye(count, *args, **kwargs):
                self.assertLess(count, n, 'production allocated a global identity')
                return original_eye(count, *args, **kwargs)
            with patch.object(np.linalg, 'eigh', side_effect=local_eigh), patch.object(np, 'zeros', side_effect=local_zeros), patch.object(np, 'eye', side_effect=local_eye):
                info = m.build(inp, meta, root/'sparse.gsoc', group='D3h')
            self.assertEqual(info['N_scalar'], n)
            self.assertEqual(sum(info['sector_sizes']), 2*n)
            self.assertLessEqual(max(dimensions), info['largest_local_dimension'])
            self.assertEqual(info['largest_local_dimension'], 120)
            self.assertLess(info['nnz'], (2*n)**2//3)


if __name__ == '__main__':
    unittest.main()
