# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# BladeRT is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Opt-in builder and cache for the disjoint P2P Direct-Push TwoShot BF16 AllReduce binary."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .build import _dependencies, _fingerprint, _valid_artifacts


def build_p2p_twoshot(home, cann):
    """Build and cache the opt-in P2P Direct-Push TwoShot binary independently from shared SDK artifacts."""
    cann = Path(cann).resolve()
    source = Path(__file__).with_name('sources')
    template_path = source / 'p2p_allreduce_twoshot.cpp.in'
    if not template_path.is_file():
        return None
    cache = Path(home).resolve() / 'native_hccl_twoshot'
    cache.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    preloaded = environment.pop('LD_PRELOAD', '').replace(' ', ':').split(':')
    preloaded = [lib for lib in preloaded if lib and Path(lib).name not in ('libmk_capture.so', 'libmega.so')]
    if preloaded:
        environment['LD_PRELOAD'] = ':'.join(preloaded)
    sdk = cann / 'compiler/tikcpp/tikcfw'
    compiler = cann / 'tools/bisheng_compiler/bin'
    includes = [sdk, sdk / 'impl', sdk / 'interface', sdk / 'lib', sdk / 'tiling',
                cann / 'include', cann / 'aarch64-linux/include']
    device_flags = [str(compiler / 'ccec'), '-O2', '-xcce', '-std=c++17',
                    '--cce-aicore-only', '--cce-aicore-arch=dav-c310-vec', '--cce-auto-sync=off',
                    '-D__AIV__', *[f'-I{p}' for p in includes]]
    bin_name = 'p2p_allreduce_push_twoshot_bfloat16.bin'
    with tempfile.TemporaryDirectory(prefix='twoshot-', dir=cache) as temporary:
        work = Path(temporary)
        raw = template_path.read_bytes()
        unit, obj = work / 'p2p_allreduce_push_twoshot_bfloat16.cpp', work / 'p2p_allreduce_push_twoshot_bfloat16.o'
        unit.write_text(raw.decode())
        link = [str(compiler / 'ld.lld'), '-m', 'aicorelinux', '-Ttext=0', '-static',
                '--no-undefined', str(obj), '-o', str(work / bin_name)]
        with (work / 'build.log').open('w') as log:
            def run(command):
                try:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment, check=True)
                except subprocess.CalledProcessError as error:
                    log.flush()
                    diagnostic = cache / f'{work.name}.failed.log'
                    shutil.copyfile(work / 'build.log', diagnostic)
                    error.stderr = diagnostic.read_text()[-8192:]
                    if hasattr(error, 'add_note'):
                        error.add_note(f'SDK build log: {diagnostic}\n{error.stderr}')
                    raise

            depfile = obj.with_suffix('.scan.d')
            run([*device_flags, '-M', '-MT', 'mk_sdk', '-MF', str(depfile), str(unit)])
            dependencies = _dependencies(depfile, work)
            inputs = dependencies | {template_path, Path(__file__)}
            inputs.update(path for path in (cann / 'compiler/version.info', cann / 'opp/version.info')
                          if path.is_file())
            fingerprint = _fingerprint(inputs, {template_path: raw})
            digest = hashlib.sha256((str(cann) + fingerprint).encode())
            for path in sorted({Path(device_flags[0]), Path(link[0])}):
                stat = path.stat()
                digest.update(f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
            root = cache / digest.hexdigest()[:24]
            lockfree = os.getenv('MK_CACHE_LOCKFREE', '1').strip().lower() not in ('0', 'off', 'false', 'no', 'n')
            if lockfree and _valid_artifacts(root, (bin_name,)):
                return root / bin_name
            root.mkdir(exist_ok=True)
            with (root / 'build.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if _fingerprint(inputs) != fingerprint:
                    raise RuntimeError('TwoShot compilation dependencies changed while waiting; retry the build')
                if _valid_artifacts(root, (bin_name,)):
                    return root / bin_name
                cdep = obj.with_suffix('.compile.d')
                run([*device_flags, '-MD', '-MT', 'mk_sdk', '-MF', str(cdep), '-c', str(unit), '-o', str(obj)])
                run(link)
                if _dependencies(cdep, work) != dependencies or _fingerprint(inputs) != fingerprint:
                    raise RuntimeError('TwoShot compilation dependencies changed during the build; retry the build')
                artifacts = {bin_name: hashlib.sha256((work / bin_name).read_bytes()).hexdigest()}
                (work / bin_name).replace(root / bin_name)
                metadata = work / 'artifacts.json'
                metadata.write_text(json.dumps(artifacts, indent=2))
                metadata.replace(root / metadata.name)
    return root / bin_name
