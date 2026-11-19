"""Native allocation admission for GSOC VNA without LOCAL_HS/LOCAL_OLP.

Compile the production truncation guard, overlap-memory eligibility functions,
and coefficient-provider adapter. MPI, thread-count and feature-selector hooks
are fixture stubs; full force arithmetic remains a native-regression task.
"""
import os
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import unittest

import test_soc_memory_default as policy

CPU = Path(__file__).resolve().parents[1]
NSOC = CPU/'overrides/nsoc/source'
SOC = CPU/'overrides/soc/source'
BASE_INPUT = dict.fromkeys("""
MD_iter SpinP_switch SO_switch Scf_RestartFromFile DFTSCF_loop MD_switch Solver
Cnt_switch LNO_flag Mixing_switch Band_disp_switch MO_fileout Dos_fileout
DosGauss_fileout Wannier_Func_Calc Wannier90_fileout CWF_fileout_flag CWF_Calc
pop_anal_aow_flag unfold_electronic_band Polarization_ABC_flag xanes_gs_fileout
xanes_calc scf_stress_flag stress_flag StressConsistency_flag Calc_ABC_flag
LNAO_calc_flag LNBO_calc_flag NBO_switch NHO_fileout NBO_fileout CDDF_on
Hub_U_switch Voronoi_OrbM_flag core_hole_state_flag cal_partial_charge flag_export_DM
Use_of_Collinear_Restart SpinP_switch_RestartFiles Pulay_SCF SCF_Control_Temp
level_fileout Constraint_NCS_switch Zeeman_NCS_switch Zeeman_NCO_switch xmcd_calc
Voronoi_Charge_flag E_Field_switch ProExpn_VNA myid Host_ID cpu_local_hs threads
peer_reject peer_route_disagreement
""".split(), 0)
BASE_INPUT.update(MD_iter=1, SpinP_switch=3, SO_switch=1, Scf_RestartFromFile=1,
                  DFTSCF_loop=1, Solver=2, Mixing_switch=1,
                  Use_of_Collinear_Restart=1, Pulay_SCF=4, level_fileout=1,
                  ProExpn_VNA=1, threads=1)
STUB = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MPI_INT 1
#define MPI_MIN 2
#define MPI_MAX 3
static int mpi_comm_level1=0,reductions=0;
static int flag(const char *name){
 const char *value=getenv(name);return value&&!strcmp(value,"1");
}
static int MPI_Abort(int comm,int code){(void)comm;exit(code);return code;}
static int MPI_Allreduce(const void *src,void *dst,int n,int type,int op,int comm){
 (void)type;(void)comm;memcpy(dst,src,(size_t)n*sizeof(int));reductions++;
 if(n==2&&op==MPI_MIN){
  if(peer_reject)((int*)dst)[0]=0;
  if(peer_route_disagreement)((int*)dst)[1]=0;
 }
 return 0;
}
int CpuC3_CompactEnabled(void){return flag("OPENMX_CPU_SOC_COMPACT");}
int CpuGSOC_CompactEnabled(void){return flag("OPENMX_CPU_GSOC_COMPACT");}
int CpuGSOC_Enabled(void){return flag("OPENMX_CPU_GSOC");}
int CpuC3_Mode(void){
 const char *mode=getenv("OPENMX_CPU_C3");return mode?atoi(mode):0;
}
int CpuGridShared_Requested(void){return flag("OPENMX_CPU_GRID_SHARED");}
int CpuNSocMemoryMixingAccepted(void){return 1;}
int CpuVnaShared_Agree(int comm){(void)comm;return flag("OPENMX_CPU_VNA_SHARED");}
int omp_get_max_threads(void){return threads;}
#include "gsoc_density_provider.h"
"""


def no_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class GSOCVNAAllocation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('cc') or shutil.which('gcc')
        if not compiler:
            raise unittest.SkipTest('C compiler unavailable')
        source = (NSOC/'truncation.unified.c').read_text()
        cls.guard = source[source.index('  int cpu_vna_requested=CpuVnaShared_Agree'):
                           source.index('  if(cpu_local_hs&&myid==Host_ID)')]
        overlap = (NSOC/'cpu_overlap_index.c').read_text()
        overlap = overlap[overlap.index('int CpuOverlapEligible(void)'):
                          overlap.index('static void fail(')]
        cls.temporary = tempfile.TemporaryDirectory(prefix='gsoc-vna-allocation-unit-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        declarations = '\n'.join(f'int {name}={value};' for name, value in BASE_INPUT.items())
        setter = '\n'.join(
            f'if(!strcmp(argv[i],"{name}")){name}=atoi(argv[i+1]);'
            for name in BASE_INPUT)
        program = declarations+'\n'+STUB+'\n'+overlap+"""
int main(int argc,char **argv){
 if((argc-1)%2)return 2;
 for(int i=1;i+1<argc;i+=2){
""" + setter + """
 }
""" + cls.guard + """
 printf("ACCEPT local_HS=%d reductions=%d\\n",cpu_local_hs,reductions);
 return 0;
}
"""
        path = cls.root/'allocation.c'
        path.write_text(program)
        cls.exe = cls.root/'allocation'
        result = subprocess.run([compiler, '-std=c99', '-Wall', '-Wextra', '-Werror',
                                 '-I'+str(SOC), str(path), '-o', str(cls.exe)],
                                text=True, capture_output=True)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.generic_env, _ = policy.SOCMemoryDefault().run_policy('C3h', 'generic')

    def run_guard(self, inputs=None, environment=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith('OPENMX_CPU_')}
        env.update(self.generic_env)
        env.update(environment or {})
        args = [piece for key, value in (inputs or {}).items() for piece in (key, str(value))]
        return subprocess.run([str(self.exe), *args], env=env, cwd=self.root,
                              text=True, capture_output=True, preexec_fn=no_core_dump)

    def test_automatic_gsoc_stream_profiles_pass_native_guard_without_local_hs(self):
        for group in policy.GENERIC_GROUPS:
            with self.subTest(group=group):
                environment, prepared = policy.SOCMemoryDefault().run_policy(group, 'generic')
                self.assertTrue(prepared['SOC_memory_policy']['eligible'])
                for key in ('LOCAL_HS', 'LOCAL_OLP'):
                    self.assertEqual(environment['OPENMX_CPU_'+key], '0')
                result = self.run_guard(environment=environment)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('CPU_VNA_GSOC_MEMORY provider=gsoc local_HS_required=0', result.stdout)
                self.assertIn('ACCEPT local_HS=0 reductions=2', result.stdout)

    def test_missing_native_memory_or_provider_capability_is_rejected(self):
        for key, value in [('SOC_MEMORY', '0'), ('GSOC', '0'), ('GSOC_COMPACT', '0'),
                           ('GRID_SHARED', '0'), ('DM_BLAS3', '0'), ('C3', '3')]:
            with self.subTest(key=key):
                result = self.run_guard(environment={'OPENMX_CPU_'+key: value})
                self.assertEqual(result.returncode, 96, result.stdout+result.stderr)
                self.assertIn('compact GSOC one-step C2N memory capability', result.stderr)

    def test_gsoc_admission_retains_full_native_physical_and_auxiliary_scope(self):
        invalid = {
            'MD_iter': 2, 'MD_switch': 1, 'Solver': 3, 'SpinP_switch': 0,
            'SO_switch': 0, 'DFTSCF_loop': 2, 'Mixing_switch': 0,
            'Use_of_Collinear_Restart': 0, 'Scf_RestartFromFile': 0,
            'SpinP_switch_RestartFiles': 1, 'Pulay_SCF': 3, 'level_fileout': 2,
            'ProExpn_VNA': 0, 'threads': 2,
        }
        for key in BASE_INPUT:
            if key not in invalid and key not in (
                    'myid', 'Host_ID', 'cpu_local_hs', 'peer_reject',
                    'peer_route_disagreement') and BASE_INPUT[key] == 0:
                invalid[key] = 1
        for key, value in invalid.items():
            with self.subTest(key=key):
                result = self.run_guard({key: value})
                self.assertEqual(result.returncode, 96, result.stdout+result.stderr)

    def test_legacy_local_hs_and_scalar_routes_remain_accepted(self):
        disabled_gsoc = {'OPENMX_CPU_GSOC': '0', 'OPENMX_CPU_GSOC_COMPACT': '0'}
        for spin, soc, steps in ((3, 1, 1), (0, 0, 40)):
            with self.subTest(spin=spin):
                result = self.run_guard({'cpu_local_hs': 1, 'SpinP_switch': spin,
                                         'SO_switch': soc, 'DFTSCF_loop': steps},
                                        disabled_gsoc)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('ACCEPT local_HS=1', result.stdout)
                self.assertNotIn('CPU_VNA_GSOC_MEMORY', result.stdout)
        for key in ('scf_stress_flag', 'stress_flag', 'StressConsistency_flag', 'threads'):
            result = self.run_guard({'cpu_local_hs': 1, key: 2}, disabled_gsoc)
            self.assertEqual(result.returncode, 96, result.stdout+result.stderr)

    def test_collective_peer_scope_or_route_disagreement_is_rejected(self):
        for peer in ('peer_reject', 'peer_route_disagreement'):
            result = self.run_guard({peer: 1})
            self.assertEqual(result.returncode, 96, result.stdout+result.stderr)

    def test_disabled_vna_does_not_add_scope_checks_or_collectives(self):
        result = self.run_guard({'threads': 4, 'MD_switch': 1},
                                {'OPENMX_CPU_VNA_SHARED': '0'})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ACCEPT local_HS=0 reductions=0', result.stdout)

    def test_projector_storage_and_cleanup_do_not_depend_on_local_hs(self):
        source = (NSOC/'truncation.unified.c').read_text()
        allocation = source[source.index('    /* DS_VNA */'):
                            source.index('    /* CntDS_VNA */')]
        self.assertNotIn('cpu_local_hs', allocation)
        self.assertIn('CpuVnaShared_Init(', allocation)
        self.assertIn('CpuVnaShared_Row(k,F_M2G[Mc_AN],h_AN,i)', allocation)
        cleanup = (NSOC/'Free_Arrays.unified.c').read_text()
        cleanup = cleanup[cleanup.index('      /* DS_VNA */'):
                          cleanup.index('      /* CntDS_VNA */')]
        self.assertNotIn('cpu_local_hs', cleanup)
        self.assertIn('if(!CpuVnaShared_Active() || Mc_AN==0)free(DS_VNA', cleanup)
        self.assertIn('CpuVnaShared_Destroy()', cleanup)
        self.assertIn('CpuDMCoefficient_Kind()==2', self.guard)
        self.assertIn('CpuSOCMemoryEligible()', self.guard)


if __name__ == '__main__':
    unittest.main()
