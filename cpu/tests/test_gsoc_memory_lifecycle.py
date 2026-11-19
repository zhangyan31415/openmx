"""Small native-provider/lifetime contracts, not a full OpenMX numerical run.

The compact store is compiled unchanged against a one-rank MPI fixture. Full
multi-rank collective ordering and energy/force/restart equivalence require the
separate native regression harness.
"""
import json
import os
from pathlib import Path
import re
import resource
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

CPU = Path(__file__).resolve().parents[1]
SOC = CPU/'overrides/soc/source'
NSOC = CPU/'overrides/nsoc/source'
MPI_FIXTURE = r"""
#ifndef MEMORY_MPI_FIXTURE_H
#define MEMORY_MPI_FIXTURE_H
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef int MPI_Comm;
#define MPI_COMM_WORLD 0
#define MPI_INT 1
#define MPI_DOUBLE 2
#define MPI_UNSIGNED_LONG_LONG 3
#define MPI_UINT64_T 4
#define MPI_SUM 5
#define MPI_MIN 6
#define MPI_MAX 7
static inline size_t mpi_bytes(int t) {
  return t==MPI_INT?sizeof(int):t==MPI_DOUBLE?sizeof(double):sizeof(uint64_t);
}
static inline int MPI_Comm_rank(MPI_Comm c,int *r){*r=0;return 0;}
static inline int MPI_Comm_size(MPI_Comm c,int *n){*n=1;return 0;}
static inline int MPI_Abort(MPI_Comm c,int code){exit(code);return code;}
static inline int MPI_Bcast(void *v,int n,int t,int root,MPI_Comm c){return 0;}
static inline int MPI_Allreduce(const void *s,void *r,int n,int t,int op,MPI_Comm c){
  memcpy(r,s,(size_t)n*mpi_bytes(t));return 0;
}
static inline int MPI_Reduce(const void *s,void *r,int n,int t,int op,int root,MPI_Comm c){
  memcpy(r,s,(size_t)n*mpi_bytes(t));return 0;
}
static inline int MPI_Alltoall(const void *s,int n,int t,void *r,int m,int u,MPI_Comm c){
  memcpy(r,s,(size_t)n*mpi_bytes(t));return 0;
}
static inline int MPI_Alltoallv(const void *s,const int *n,const int *d,int t,
                              void *r,const int *m,const int *e,int u,MPI_Comm c){
  memcpy((char*)r+e[0]*mpi_bytes(u),(const char*)s+d[0]*mpi_bytes(t),
         n[0]*mpi_bytes(t));return 0;
}
#endif
"""
STORE_FIXTURE = r"""
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "cpu_gsoc_compact.c"
static int legacy=0,releases=0;
int CpuC3_CompactEnabled(void){return legacy;}
int CpuC3_CompactLocalBands(void){return 3;}
int CpuC3_CompactSortedBand(int b){return b+11;}
int CpuC3_CompactPack(int r,int nr,int b,int nb,void *v,int ld){return 17;}
void CpuC3_CompactRelease(void){releases++;}
#include "gsoc_density_provider.h"
int main(int argc,char **argv){
  const char *mode=argc>1?argv[1]:"normal";
  setenv("OPENMX_CPU_GSOC_COMPACT","1",1);
  if(!strcmp(mode,"before")){CpuDMCoefficient_LocalBands();return 1;}
  if(!strcmp(mode,"conflict")){legacy=1;CpuDMCoefficient_Kind();return 1;}
  if(!strcmp(mode,"empty")){
    C.built=1;C.nlocal=0;assert(CpuDMCoefficient_LocalBands()==0);
    CpuDMCoefficient_Release();return 0;
  }
  if(!strcmp(mode,"none")||!strcmp(mode,"legacy")){
    legacy=!strcmp(mode,"legacy");setenv("OPENMX_CPU_GSOC_COMPACT","0",1);
    assert(CpuDMCoefficient_Kind()==legacy);
    if(legacy){
      assert(CpuDMCoefficient_LocalBands()==3);
      assert(CpuDMCoefficient_SortedBand(0)==11);
      assert(CpuDMCoefficient_Pack(0,0,0,0,NULL,0)==17);
    }
    CpuDMCoefficient_Release();assert(releases==legacy);return 0;
  }
  CpuGSOCCompactSector sec[3]={{0}};
  for(int k=0;k<3;k++){
    sec[k].n=2;sec[k].ofs=2*k;sec[k].dtype=k==2?1:2;
    sec[k].partner=k==1?0:-1;sec[k].child=k==0?1:-1;
    sec[k].nr=sec[k].nc=2;sec[k].nb=1;sec[k].nprows=sec[k].npcols=1;
  }
  double z=1./sqrt(2.);
  dcomplex q[4]={{z/sqrt(2.),0},{z/sqrt(3.),0},
                 {0,z/sqrt(2.)},{0,-z/sqrt(3.)}};
  double realq[4]={z/sqrt(5.),z/sqrt(7.),z/sqrt(5.),-z/sqrt(7.)};
  sec[0].Q=malloc(sizeof(q));memcpy(sec[0].Q,q,sizeof(q));
  sec[2].Q=malloc(sizeof(realq));memcpy(sec[2].Q,realq,sizeof(realq));
  int64_t cp[7]={0,1,2,3,4,5,6};int rows[6]={0,1,3,4,2,5};
  dcomplex values[6]={{0,1},{1,0},{0,1},{-1,0},{1,0},{1,0}};
  double eigen[6]={-.4,.9,-.4,.9,-1.2,.25},ko[7]={0};
  CpuGSOC_CompactBuild(MPI_COMM_WORLD,6,3,sec,cp,rows,values,eigen,6,ko);
  assert(!sec[0].Q&&!sec[1].Q&&!sec[2].Q);
  /* Build owns a copy: retiring/modifying the solver basis must not affect Pack. */
  memset(cp,0,sizeof(cp));memset(rows,0,sizeof(rows));memset(values,0,sizeof(values));
  assert(CpuDMCoefficient_Kind()==2&&CpuDMCoefficient_LocalBands()==6);
  assert(CpuGSOC_CompactBytes()>0);
  dcomplex packed[36],physical[6];
  assert(CpuDMCoefficient_Pack(0,6,0,6,packed,6)==0);
  printf("PACK [");
  for(int b=0;b<6;b++){
    assert(CpuDMCoefficient_SortedBand(b)==b+1);
    assert(CpuGSOC_CompactGetPhysical(b+1,physical)==0);
    assert(!memcmp(physical,packed+6*b,sizeof(physical)));
    if(b)printf(",");
    printf("[%.17g",ko[b+1]);
    for(int r=0;r<6;r++)printf(",%.17g,%.17g",packed[6*b+r].r,packed[6*b+r].i);
    printf("]");
  }
  puts("]");
  CpuDMCoefficient_Release();assert(CpuGSOC_CompactBytes()==0&&releases==0);
  assert(CpuGSOC_CompactPack(0,6,0,1,physical,6)==-1);
  assert(CpuGSOC_CompactGetPhysical(1,physical)==-1);
  CpuDMCoefficient_Release();assert(CpuGSOC_CompactBytes()==0&&releases==0);
  if(!strcmp(mode,"after"))CpuDMCoefficient_LocalBands();
  return 0;
}
"""


def no_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class GSOCMemoryNativeFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cc = shutil.which('cc') or shutil.which('gcc')
        if not cls.cc:
            raise unittest.SkipTest('C compiler unavailable')
        cls.temporary = tempfile.TemporaryDirectory(prefix='gsoc-memory-unit-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        (cls.root/'mpi.h').write_text(MPI_FIXTURE)
        (cls.root/'openmx_common.h').write_text('typedef struct {double r,i;} dcomplex;\n')
        (cls.root/'store.c').write_text(STORE_FIXTURE)
        cls.store = cls.root/'store'
        cls.compile(cls.root/'store.c', cls.store)
        cls.remapped = cls.root/'store-remapped'
        cls.compile(cls.root/'store.c', cls.remapped, '-DGSOC_DENSITY_REMAP_C3_API')

    @classmethod
    def compile(cls, source, exe, *flags, extra=()):
        result = subprocess.run([cls.cc, '-std=gnu99', '-O1', '-I'+str(cls.root),
                                 '-I'+str(SOC), *flags, str(source), *map(str, extra),
                                 '-lm', '-o', str(exe)], text=True, capture_output=True)
        if result.returncode:
            raise AssertionError(result.stderr)

    def run_store(self, mode, exe=None):
        return subprocess.run([str(exe or self.store), mode], cwd=self.root,
                              capture_output=True, text=True, preexec_fn=no_core_dump)

    def test_provider_dispatch_and_release_with_or_without_consumer_remap(self):
        for exe in (self.store, self.remapped):
            for mode in ('none', 'legacy', 'empty', 'normal'):
                with self.subTest(exe=exe.name, mode=mode):
                    result = self.run_store(mode, exe)
                    self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_retired_or_unbuilt_store_never_silently_reports_zero_bands(self):
        for mode in ('before', 'after'):
            result = self.run_store(mode)
            self.assertEqual(result.returncode, 95, result.stdout+result.stderr)
            self.assertIn('before solve or after retirement', result.stderr)
        result = self.run_store('conflict')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('simultaneous C3 and GSOC', result.stderr)

    def test_compact_ownership_preserves_complex_tr_real_and_nonorthogonal_trace(self):
        result = self.run_store('normal')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = np.asarray(json.loads(next(line[5:] for line in result.stdout.splitlines()
                                         if line.startswith('PACK '))))
        eigen = data[:, 0]
        coefficient = (data[:, 1::2]+1j*data[:, 2::2]).T
        q = np.diag(1/np.sqrt([2., 3.])) @ np.array([[1, 1j], [1, -1j]])/np.sqrt(2.)
        realq = np.diag(1/np.sqrt([5., 7.])) @ np.array([[1, 1], [1, -1]])/np.sqrt(2.)
        reference = np.zeros((6, 6), complex)
        reference[:2, :2] = np.diag([1j, 1]) @ q
        reference[3:5, 2:4] = np.diag([1j, -1]) @ q.conj()
        reference[np.ix_([2, 5], [4, 5])] = realq
        order = [4, 0, 2, 5, 1, 3]
        np.testing.assert_allclose(coefficient, reference[:, order], rtol=0, atol=1e-15)
        np.testing.assert_allclose(eigen, [-1.2, -.4, -.4, .25, .9, .9], rtol=0, atol=1e-15)
        overlap = np.diag([2., 3., 5., 2., 3., 7.])
        np.testing.assert_allclose(coefficient.conj().T @ overlap @ coefficient,
                                   np.eye(6), rtol=0, atol=1e-15)
        occupations = np.array([.99, .7, .7, .31, .08, .08])
        density = (coefficient*occupations) @ coefficient.conj().T
        edm = (coefficient*(occupations*eigen)) @ coefficient.conj().T
        np.testing.assert_allclose(density, density.conj().T, rtol=0, atol=1e-15)
        np.testing.assert_allclose(edm, edm.conj().T, rtol=0, atol=1e-15)
        self.assertAlmostEqual(np.trace(density @ overlap).real, occupations.sum(), places=14)
        self.assertAlmostEqual(np.trace(edm @ overlap).real, occupations @ eigen, places=14)

    def test_native_retirement_guard_rejects_scope_changes_before_freeing(self):
        source = (NSOC/'DFT.unified.c').read_text()
        match = re.search(r'int valid=(!cpu_soc_compact_memory \|\|.*?);', source, re.S)
        self.assertIsNotNone(match)
        defaults = {
            'cpu_soc_compact_memory': 1, 'MD_iter': 1, 'DFTSCF_loop': 1,
            'Mixing_switch': 1, 'Pulay_SCF': 4, 'SCF_Control_Temp': 0,
            'Use_of_Collinear_Restart': 1, 'Scf_RestartFromFile': 1,
            'SpinP_switch_RestartFiles': 0, 'level_fileout': 1,
            'Constraint_NCS_switch': 0, 'Zeeman_NCS_switch': 0,
            'Zeeman_NCO_switch': 0, 'xmcd_calc': 0,
            'Voronoi_Charge_flag': 0, 'E_Field_switch': 0,
        }
        text = '#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n'
        text += '\n'.join('int '+key+'='+str(value)+';' for key, value in defaults.items())
        text += '\nint main(int argc,char **argv){\n'
        for key in defaults:
            text += 'if(argc==3&&!strcmp(argv[1],"'+key+'"))'+key+'=atoi(argv[2]);\n'
        text += 'printf("%d\\n",'+match.group(1)+');return 0;}\n'
        path, exe = self.root/'scope.c', self.root/'scope'
        path.write_text(text)
        self.compile(path, exe)
        def valid(*args):
            run = subprocess.run([str(exe), *args], cwd=self.root, text=True,
                                 capture_output=True, check=True)
            return int(run.stdout)
        self.assertEqual(valid(), 1)
        for key, value in defaults.items():
            if key == 'cpu_soc_compact_memory':
                continue
            changed = 3 if key == 'Pulay_SCF' else 2 if key in (
                'MD_iter', 'DFTSCF_loop', 'level_fileout') else 1-value
            with self.subTest(key=key):
                self.assertEqual(valid(key, str(changed)), 0)
        self.assertEqual(valid('cpu_soc_compact_memory', '0'), 1)

    def test_collective_fingerprint_covers_memory_lifetime_selectors(self):
        source = self.root/'guard.c'
        source.write_text(r"""
#include <stdio.h>
#include <string.h>
#include "gsoc_runtime_guard.h"
int main(void){
  GsocRuntimeInput i={0};GsocRuntimeConfig c;char error[256];
  i.solver=2;i.spin=3;i.soc=1;i.scf_steps=1;i.c2n=1;i.restart=1;i.atoms=1;
  if(gsoc_runtime_capture(&c,&i,error,sizeof(error))){puts(error);return 1;}
  printf("%llu %llu\n",(unsigned long long)c.environment_digest[0],
         (unsigned long long)c.environment_digest[1]);return 0;
}
""")
        exe = self.root/'guard'
        self.compile(source, exe, '-DGSOC_RUNTIME_GUARD_STANDALONE',
                     extra=(SOC/'gsoc_runtime_guard.c',))
        payload = struct.pack('<6iq', 0x47534f43, 1, 1, 1, 2, 1, 2)
        payload += struct.pack('<6i', 1, 1, 2, 2, -1, -1)
        basis = self.root/'basis'
        basis.write_bytes(payload+bytes(300-len(payload)))
        env = {k: v for k, v in os.environ.items() if not k.startswith('OPENMX_CPU_')}
        env.update(OPENMX_CPU_GSOC='1', OPENMX_CPU_GSOC_BASIS=str(basis),
                   OPENMX_CPU_GSOC_COMPACT='1', OPENMX_CPU_DM_BLAS3='1')
        def fingerprint(environment):
            run = subprocess.run([str(exe)], env=environment, cwd=self.root,
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
            return run.stdout
        for key in ('SOC_MEMORY', 'VNA_FORCE_STREAM', 'VNA_SHARED', 'VNA_RAW0',
                    'GRID_SHARED', 'GRID_FIELDS_SHARED', 'ONESTEP_HISTORY',
                    'LOCAL_HS', 'LOCAL_OLP', 'OWNER_SPARSE', 'FORCE_DM_SHARED'):
            with self.subTest(key=key):
                name = 'OPENMX_CPU_'+key
                self.assertNotEqual(fingerprint({**env, name: '0'}),
                                    fingerprint({**env, name: '1'}))


class GSOCMemorySourceContract(unittest.TestCase):
    def test_dft_uses_explicit_provider_lifetimes_and_audits_before_retirement(self):
        source = (NSOC/'DFT.unified.c').read_text()
        self.assertIn('#include "gsoc_density_provider.h"', source)
        self.assertNotIn('cpu_soc_memory&&CpuC3_CompactEnabled()', source)
        early = source[source.index('if(cpu_soc_grid_suspended){'):
                       source.index('time11 += Set_Density_Grid(Cnt_kind,Calc_CntOrbital_ON,DM[0],Density_Grid_B);')]
        stages = ['for(int component=7;component<=10;component++)',
                  'gsoc_native_density_audit(ko_noncol)',
                  'CpuDMCoefficient_Release()', 'free(CDM1)',
                  'CpuGridShared_BeginRebuild()', 'Set_Orbitals_Grid(Cnt_kind)']
        positions = [early.index(stage) for stage in stages]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('cpu_soc_density_audited=1', early)
        self.assertIn('if(!cpu_soc_density_audited)gsoc_native_density_audit', source)
        self.assertIn('if(!cpu_soc_edm_done)', source)
        cleanup = source[source.index('void Allocate_Free_Cluster_NonCol(int todo_flag)\n{'):]
        self.assertIn('CpuDMCoefficient_Release();', cleanup)
        preflight = source[source.index('int cpu_soc_provider='):source.index('int flags[4];')]
        for guard in ('MPI_MIN', 'MPI_MAX', 'Use_of_Collinear_Restart==1',
                      'Pulay_SCF>=4', '!SCF_Control_Temp', 'level_fileout<2'):
            self.assertIn(guard, preflight)
        # Suspend() returns whether pages were actually removed, not whether
        # the grid needs rebuilding. Even a safe MADV_REMOVE no-op must rebuild.
        self.assertIn('CpuGridShared_Suspend();cpu_soc_grid_suspended=1;', source)

    def test_solver_reclaims_only_dead_scratch_and_retains_export_reference(self):
        source = (SOC/'cpu_gsoc.c').read_text()
        sector = source[source.index('static void gsolve_sector'):source.index('typedef struct{double e;int source;}')]
        self.assertLess(sector.index('before_gsoc_sector_workspace'), sector.index('void*H='))
        self.assertLess(sector.index('t->Q=Q;free(H);free(S);'),
                        sector.index('after_gsoc_sector_workspace'))
        tail = source[source.index('void CpuGSOC_Solve'):]
        self.assertLess(tail.index('gexport_reference()'), tail.index('CpuGSOC_Release()'))
        self.assertLess(tail.index('CpuGSOC_Release()'), tail.index('after_gsoc_solver_scratch'))
        release = source[source.index('void CpuGSOC_Release'):source.index('void CpuGSOC_Solve')]
        self.assertIn('if(!gexport_enabled())free(G.mp)', release)
        self.assertNotIn('CompactRelease', release)
        self.assertNotIn('free(gexport_probe)', release)

    def test_build_remaps_kernel_not_dft_or_provider_implementations(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('memory_build', CPU/'build.py')
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        selection = json.loads((CPU/'overrides/nsoc/UNIFIED_SELECTION.json').read_text())
        units = build.source_plan(selection, profile='unified')['units']
        for unit in units:
            if Path(unit['source']).name in ('DFT.unified.c', 'cpu_gsoc.c', 'cpu_gsoc_compact.c'):
                self.assertNotIn('-DGSOC_DENSITY_REMAP_C3_API', unit.get('flags', []))
        kernel = next(unit for unit in units if unit['object'] == 'cpu_dm_compact_trim.gsoc.o')
        self.assertIn('-DGSOC_DENSITY_REMAP_C3_API', kernel['flags'])
        cluster = (SOC/'Cluster.compact.c').read_text()
        self.assertIn('compact=CpuDMCoefficient_Enabled()', cluster)
        self.assertIn('CpuDMCoefficient_LocalBands()', cluster)


if __name__ == '__main__':
    unittest.main()
