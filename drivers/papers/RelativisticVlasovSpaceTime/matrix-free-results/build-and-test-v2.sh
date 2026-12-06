#!/bin/bash
# usage: build-and-test-branch.sh <source dir> <build dir> <test dir>
set -e
SRC=$1; BLD=$2; TST=$3
mkdir -p $TST
sed -e "s|-B /workspace/deps/camellia-build|-B $BLD|" -e "s|-S /workspace/camellia|-S $SRC|" /workspace/deps/camellia-configure.sh > $TST/configure.sh
bash $TST/configure.sh > $TST/configure.log 2>&1
cd $BLD && ninja -j2 Camellia > $TST/build.log 2>&1
python3 - $BLD $TST <<'PY'
import json, re, sys
bld, tst = sys.argv[1], sys.argv[2]
out = []
for c in json.load(open(bld + '/compile_commands.json')):
    f = c['file']
    if '/unit_tests/CMakeFiles' in c.get('output','') or 'runTests.dir' in (c.get('command') or ''):
        if f.endswith("unit_tests/SeparableTensorIPTests.cpp") or f.endswith("unit_tests/BoxCellDPGOperatorTests.cpp") or f.endswith('unit_tests/Teuchos_StandardParallelUnitTestMain.cpp'):
            cmd = c.get('command') or ' '.join(c['arguments'])
            cmd = re.sub(r'-o \S+', '-o ' + tst + '/' + f.split('/')[-1].replace('.cpp', '.o'), cmd)
            out.append('cd %s && %s' % (c['directory'], cmd))
open(tst + '/compile.sh', 'w').write('set -e\n' + '\n'.join(out) + '\n')
PY
bash $TST/compile.sh > $TST/compile.log 2>&1
LINK=$(ninja -t commands runTests | tail -1)
python3 - "$LINK" $BLD $TST <<'PY'
import sys
cmd, bld, tst = sys.argv[1], sys.argv[2], sys.argv[3]
toks = cmd.replace(': && ', '').split(' && :')[0].split()
toks = [t for t in toks if not (t.startswith('unit_tests/CMakeFiles/runTests.dir/') and t.endswith('.o'))]
i = toks.index('-o'); toks[i+1] = tst + '/runSeparableTests'
toks.insert(i, tst + '/SeparableTensorIPTests.o'); toks.insert(i, tst + '/BoxCellDPGOperatorTests.o'); toks.insert(i, tst + '/Teuchos_StandardParallelUnitTestMain.o')
open(tst + '/link.sh', 'w').write('cd ' + bld + ' && ' + ' '.join(toks) + '\n')
PY
bash $TST/link.sh > $TST/link.log 2>&1
cd $TST && ./runSeparableTests --details=ALL > run.log 2>&1 || true
grep -E "\[Passed\]|\[FAILED\]|Summary|End Result" run.log
