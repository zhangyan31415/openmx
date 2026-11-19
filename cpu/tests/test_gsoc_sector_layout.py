"""GSOC keeps full groups and diagnoses unsupported zero-local-matrix layouts.

Compile the actual tiny native guard, not ELPA. This only checks the existing
local nonempty-matrix boundary and its actionable error; no zero-rank support,
sector merging, reduced subgroup or new MPI layout is introduced.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1]/'overrides/soc/source/cpu_gsoc.c'


class GSOCSectorLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('cc') or shutil.which('gcc')
        if not compiler:
            raise unittest.SkipTest('C compiler unavailable')
        source = SOURCE.read_text()
        start = source.index('static void gcheck_sector_layout(')
        guard = source[start:source.index('static void* gmem(', start)]
        cls.temporary = tempfile.TemporaryDirectory(prefix='gsoc-layout-unit-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        unit = cls.root/'layout.c'
        unit.write_text("""
#include <stdio.h>
#include <stdlib.h>
typedef struct {int n,nr,nc;} GSec;
static int np_rows2,np_cols2,my_prow2,my_pcol2;
static void gdie(const char *message){fprintf(stderr,"%s\\n",message);exit(94);}
""" + guard + """
int main(int argc,char **argv){
 if(argc!=6)return 2;
 int n=atoi(argv[1]);np_rows2=atoi(argv[2]);np_cols2=atoi(argv[3]);
 my_prow2=atoi(argv[4]);my_pcol2=atoi(argv[5]);
 if(n<1||np_rows2<1||np_cols2<1)return 2;
 /* Block size one: the actual supported guard receives numroc local sizes. */
 GSec sector={n,n/np_rows2+(my_prow2<n%np_rows2),
                 n/np_cols2+(my_pcol2<n%np_cols2)};
 gcheck_sector_layout(3,&sector);puts("nonempty local matrix");return 0;
}
""")
        cls.executable = cls.root/'layout'
        result = subprocess.run([compiler, '-std=c99', '-Wall', '-Wextra', '-Werror',
                                 str(unit), '-o', str(cls.executable)],
                                capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stderr)

    def run_layout(self, n, rows, cols, row, col):
        return subprocess.run([str(self.executable), *map(str, (n, rows, cols, row, col))],
                              cwd=self.root, capture_output=True, text=True)

    def test_singleton_sector_rejects_empty_ranks_with_actionable_dimensions(self):
        for rows, cols in ((2, 1), (1, 2), (2, 2)):
            failed = 0
            for row in range(rows):
                for col in range(cols):
                    with self.subTest(grid=(rows, cols), coord=(row, col)):
                        result = self.run_layout(1, rows, cols, row, col)
                        nr, nc = int(row == 0), int(col == 0)
                        if nr and nc:
                            self.assertEqual(result.returncode, 0, result.stderr)
                            continue
                        failed += 1
                        self.assertEqual(result.returncode, 94)
                        for detail in ('sector=3', 'n=1', f'BLACS={rows}x{cols}',
                                       f'coord=({row},{col})', f'nr={nr} nc={nc}',
                                       'ELPA requires nonempty local matrices',
                                       'reduce MPI ranks; full selected group retained'):
                            self.assertIn(detail, result.stderr)
            self.assertEqual(failed, rows*cols-1)

    def test_existing_nonempty_layouts_remain_accepted(self):
        for n, rows, cols in ((1, 1, 1), (2, 2, 1), (2, 1, 2), (2, 2, 2), (5, 2, 2)):
            for row in range(rows):
                for col in range(cols):
                    with self.subTest(n=n, grid=(rows, cols), coord=(row, col)):
                        result = self.run_layout(n, rows, cols, row, col)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stderr, '')

    def test_guard_uses_actual_numroc_results_before_descriptor_creation(self):
        source = SOURCE.read_text()
        load = source[source.index('static void gload(void)'):source.index('static void gblocks_init')]
        self.assertLess(load.index('t->nr=numroc_'), load.index('gcheck_sector_layout(k,t)'))
        self.assertLess(load.index('t->nc=numroc_'), load.index('gcheck_sector_layout(k,t)'))
        self.assertLess(load.index('gcheck_sector_layout(k,t)'), load.index('descinit_'))


if __name__ == '__main__':
    unittest.main()
