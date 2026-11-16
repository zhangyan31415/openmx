"""Joint C3/mirror sectors must reproduce full nonorthogonal spectra."""
from pathlib import Path
import contextlib,importlib.util,io,json,struct,tempfile,unittest,subprocess,sys
import numpy as np
from scipy.linalg import eigh
CPU=Path(__file__).resolve().parents[1]
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load('c3h_spinor',CPU/'geometry/prepare_soc_basis.py')
prep=load('c3h_prepare',CPU/'geometry/prepare.py')
api=load('c3h_input',CPU/'tools/input_symmetry.py')
class C3h(unittest.TestCase):
 def fixture(self,root,vertical=False,orbit=False):
  w=np.array([[0,-1,0],[1,-1,0],[0,0,1]],int)
  mirror=np.array([[1,-1,0],[0,-1,0],[0,0,1]],int) if vertical else np.diag([1,1,-1])
  ops=[np.linalg.matrix_power(w,k)for k in range(3)]+[mirror@np.linalg.matrix_power(w,k)for k in range(3)]
  cell=np.array([[5.,0,0],[-2.5,5*np.sqrt(3)/2,0],[0,0,16.]])
  atoms=[np.mod(o@np.array([.13,.27,.17]),1)for o in ops]if orbit else [np.zeros(3)]
  text='''System.Name test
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
X X7.0-s1p1d1 X_PBE19
Definition.of.Atomic.Species>
Atoms.Number '''+str(len(atoms))+'''
Atoms.SpeciesAndCoordinates.Unit FRAC
<Atoms.SpeciesAndCoordinates
'''+''.join(str(i+1)+' X '+' '.join(map(str,a))+' 0.5 0.5\n'for i,a in enumerate(atoms))+'''Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit Ang
<Atoms.UnitVectors
'''+''.join(' '.join(map(str,r))+'\n'for r in cell)+'''Atoms.UnitVectors>
'''
  inp=root/'input.dat';inp.write_text(text);st=m.detector.parse_openmx(inp)
  checked=m.detector._build_operation_set(st,ops,np.zeros((6,3)),1e-6,1.)
  self.assertTrue(checked['valid']);meta=root/'symmetry.json';meta.write_text(json.dumps({'selected':checked}));return inp,meta,checked
 def test_auto_selects_all_six_operations(self):
  with tempfile.TemporaryDirectory()as t:
   _,_,g=self.fixture(Path(t));kind,ops=prep.select_subgroup(g,'auto',m)
   self.assertEqual(kind,'C3h');self.assertEqual(len(ops),6)
   self.assertEqual(prep.select_subgroup(g,'C3',m)[0],'C3')
 def test_explicit_c3h_and_input_contract(self):
  q=api.request({'scf.symmetry':'on','scf.symmetry.mode':'user','scf.symmetry.pointgroup':'c3h'})
  self.assertEqual(q['group'],'C3h')
  with tempfile.TemporaryDirectory()as t:
   _,_,g=self.fixture(Path(t));self.assertEqual(prep.select_subgroup(g,'C3h',m)[0],'C3h')
 def test_vertical_mirror_is_not_c3h(self):
  with tempfile.TemporaryDirectory()as t:
   _,_,g=self.fixture(Path(t),vertical=True)
   self.assertEqual(prep.select_subgroup(g,'auto',m)[0],'C3')
   with self.assertRaises(ValueError):prep.select_subgroup(g,'C3h',m)
 def test_scalar_joint_blocks_nonorthogonal(self):
  with tempfile.TemporaryDirectory()as t,contextlib.redirect_stdout(io.StringIO()):
   root=Path(t);inp,meta,g=self.fixture(root);scalar=load('c3h_scalar',CPU/'geometry/metadata/prepare_nsoc_auto.py')
   info=scalar.build(inp,meta,root/'scalar.nsym');self.assertEqual(info['sector_count'],4)
   with(root/'scalar.nsym').open('rb')as f:
    hd=struct.unpack('<9i',f.read(36));n=hd[3];sizes=list(hd[5:5+hd[4]]);nnz=struct.unpack('<q',f.read(8))[0];f.read(8*hd[2]+120)
    ptr=np.frombuffer(f.read((n+1)*8),'<i8');rows=np.frombuffer(f.read(nnz*4),'<i4');val=np.frombuffer(f.read(nnz*8),'<f8');u=np.zeros((n,n))
    for j in range(n):u[rows[ptr[j]:ptr[j+1]],j]=val[ptr[j]:ptr[j+1]]
   self.assertLess(m.error(u.T@u-np.eye(n)),1e-12)
   reps=[];provider=m.detector._load_orbital_rotation_provider()
   from scipy.linalg import block_diag
   for op in g['operations']:reps.append(block_diag(*[provider(l,np.array(op['R_cart_orthogonal'])).real for l in 'spd']))
   rng=np.random.default_rng(173);z=rng.normal(size=(n,n));project=lambda x:sum(r@((x+x.T)/2)@r.T for r in reps)/6
   h=project(z);s=project(z@z.T)+np.eye(n);full=eigh(h,s,eigvals_only=True);es=[];vs=[];start=0
   for count in sizes:
    q=u[:,start:start+count];e,c=eigh(q.T@h@q,q.T@s@q);es.extend(e);vs.append(q@c);start+=count
   c=np.column_stack(vs);es=np.array(es)
   self.assertLess(m.error(np.sort(es)-full),1e-12);self.assertLess(m.error(h@c-(s@c)*es),1e-12);self.assertLess(m.error(c.T@s@c-np.eye(n)),1e-12)
 def test_spinor_joint_blocks_nonorthogonal_and_partners(self):
  with tempfile.TemporaryDirectory()as t:
   root=Path(t);inp,meta,g=self.fixture(root);out=root/'soc.gsoc';info=m.build(inp,meta,out,group='C3h')
   self.assertEqual(info['selected_subgroup'],'C3h');self.assertTrue(info['full_point_group_reduction']);self.assertEqual(info['binary_version'],2);self.assertEqual(len(info['sector_sizes']),6)
   self.assertEqual(sum(p<0 for p in info['partner']),3)
   with out.open('rb')as f:
    hd=struct.unpack('<6iq',f.read(32));nat,n,nsec,nops,nnz=hd[2:];sizes=np.frombuffer(f.read(nsec*4),'<i4');f.read(nsec*8+72+nat*8+nops*(96+nat*4));ptr=np.frombuffer(f.read((2*n+1)*8),'<i8');rows=np.frombuffer(f.read(nnz*4),'<i4');val=np.frombuffer(f.read(nnz*16),'<c16');u=np.zeros((2*n,2*n),complex)
    for j in range(2*n):u[rows[ptr[j]:ptr[j+1]],j]=val[ptr[j]:ptr[j+1]]
   provider=m.detector._load_orbital_rotation_provider();from scipy.linalg import block_diag
   reps=[]
   for op in info['operations']:
    r=np.array(op['R_cart_orthogonal']);orb=block_diag(*[provider(l,r).real for l in 'spd']);reps.append(np.kron(m.spin_rotation(np.linalg.det(r)*r),orb))
   tr=m.time_reversal(n);rng=np.random.default_rng(174);z=rng.normal(size=(2*n,2*n))+1j*rng.normal(size=(2*n,2*n))
   def project(x):
    x=(x+x.conj().T)/2;x=(x+tr@x.conj()@tr.conj().T)/2;return sum(r@x@r.conj().T for r in reps)/6
   h=project(z);s=project(z@z.conj().T)+np.eye(2*n);full=eigh(h,s,eigvals_only=True);es=[];vs=[];saved={};start=0
   for k,count in enumerate(sizes):
    q=u[:,start:start+count];start+=count;p=info['partner'][k]
    for r in reps:self.assertLess(m.error(r@q-q@(q.conj().T@r@q)),1e-12)
    if p<0:e,c=eigh(q.conj().T@h@q,q.conj().T@s@q);saved[k]=(e,c,q)
    else:
     e,c,source=saved[p];c=c.conj();self.assertLess(m.error(q-tr@source.conj()),1e-12)
    es.extend(e);vs.append(q@c)
   c=np.column_stack(vs);es=np.array(es);self.assertLess(m.error(np.sort(es)-full),1e-12);self.assertLess(m.error(h@c-(s@c)*es),2e-12);self.assertLess(m.error(c.conj().T@s@c-np.eye(2*n)),1e-12)
   f=1/(1+np.exp(es));d=(c*f)@c.conj().T;self.assertLess(abs(np.trace(d@s).real-f.sum()),1e-12)
 def test_six_atom_orbit_retains_full_dimension(self):
  with tempfile.TemporaryDirectory()as t:
   root=Path(t);inp,meta,g=self.fixture(root,orbit=True);info=m.build(inp,meta,root/'soc.gsoc',group='C3h');self.assertEqual(info['N_scalar'],54);self.assertEqual(sum(info['sector_sizes']),108);self.assertEqual(len(info['operations']),6)
 def test_bootstrap_uses_joint_scalar_and_axial_spinor_maps(self):
  old=load('c3h_bootstrap_fixture',CPU/'tests/test_bootstrap.py');boot=load('c3h_bootstrap',CPU/'geometry/bootstrap.py')
  text=old.INPUT.replace('PointGroup D2','PointGroup C3h').replace('0 14 0','-6 10.392304845413264 0')
  for phase in ['nsoc','soc']:
   raw=text if phase=='nsoc'else text.replace('scf.SpinPolarization off','scf.SpinPolarization NC\nscf.SpinOrbit.Coupling on\nscf.restart C2N').replace('scf.maxIter 40','scf.maxIter 1').replace('HS.fileout off','HS.fileout on')
   with tempfile.TemporaryDirectory()as t,contextlib.redirect_stdout(io.StringIO()):
    root=Path(t);inp,out=old.Bootstrap().fixture(root,raw);result=boot.bootstrap(inp,out,phase,out/'environment.txt',runtime_cwd=root)
    self.assertEqual(result['selected_group'],'C3h');self.assertEqual(result['SOC_route'],'generic')
    metadata=json.loads((out/'metadata/PREPARED.json').read_text());self.assertEqual(metadata['NSOC_basis_version'],2)
    selected=json.loads((out/'metadata/selected.symmetry.json').read_text());self.assertEqual(len(selected['selected']['operations']),6)
    if phase=='soc':
     spin=json.loads(Path(metadata['files']['soc_metadata']).read_text());self.assertEqual(spin['binary_version'],2)
 def test_workflow_cli_prepares_explicit_c3h(self):
  old=load('c3h_cli_fixture',CPU/'tests/test_bootstrap.py');boot=load('c3h_cli_bootstrap',CPU/'geometry/bootstrap.py')
  text=old.INPUT.replace('PointGroup D2','PointGroup C3h').replace('0 14 0','-6 10.392304845413264 0')
  with tempfile.TemporaryDirectory()as t,contextlib.redirect_stdout(io.StringIO()):
   root=Path(t);inp,out=old.Bootstrap().fixture(root,text);boot.bootstrap(inp,out,'nsoc',out/'environment.txt',runtime_cwd=root)
   result=subprocess.run([sys.executable,str(CPU/'tools/workflow.py'),'prepare','--nsoc-input',str(out/'canonical/nsoc.dat'),'--soc-input',str(out/'canonical/soc.dat'),'--output',str(root/'cli'),'--group','C3h'],text=True,capture_output=True)
   self.assertEqual(result.returncode,0,result.stderr)
   self.assertEqual(json.loads((root/'cli/PREPARED.json').read_text())['selected_group'],'C3h')
if __name__=='__main__':unittest.main()
