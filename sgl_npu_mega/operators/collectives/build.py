# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# BladeRT is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cache SDK communication adapters independently of model, layer and shape."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile


def _arch_prefix() -> str:
    env_arch = os.environ.get('ARCH_PREFIX', '').strip()
    if env_arch:
        return env_arch
    return 'aarch64-linux' if platform.machine().lower() in ('aarch64', 'arm64') else 'x86_64-linux'


def _lockfree_cache() -> bool:
    return os.environ.get('MK_CACHE_LOCKFREE', '1').strip().lower() not in ('0', 'off', 'false', 'no')


def _compiler_env() -> dict[str, str]:
    environment = dict(os.environ)
    preloaded = environment.pop('LD_PRELOAD', '').replace(' ', ':').split(':')
    preloaded = [lib for lib in preloaded if lib and Path(lib).name not in ('libmk_capture.so', 'libmega.so')]
    if preloaded:
        environment['LD_PRELOAD'] = ':'.join(preloaded)
    return environment


def _device_toolchain(cann):
    arch = _arch_prefix()
    sdk = cann / 'compiler/tikcpp/tikcfw'
    compiler = cann / 'tools/bisheng_compiler/bin'
    includes = [sdk, sdk / 'impl', sdk / 'interface', sdk / 'lib', sdk / 'tiling',
                cann / 'include', cann / f'{arch}/include']
    device_flags = [str(compiler / 'ccec'), '-O2', '-xcce', '-std=c++17',
                    '--cce-aicore-only', '--cce-aicore-arch=dav-c310-vec', '--cce-auto-sync=off',
                    '-D__AIV__', *[f'-I{p}' for p in includes]]
    return arch, sdk, compiler, device_flags


def _run_sdk_command(command, *, log, cache, work, env):
    try:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    except subprocess.CalledProcessError as error:
        log.flush()
        diagnostic = cache / f'{work.name}.failed.log'
        shutil.copyfile(work / 'build.log', diagnostic)
        error.stderr = diagnostic.read_text()[-8192:]
        if hasattr(error, 'add_note'):
            error.add_note(f'SDK build log: {diagnostic}\n{error.stderr}')
        raise


def _build_plan(source, cann, work, templates):
    arch, sdk, compiler, device_flags = _device_toolchain(cann)
    units, links, sdk_objects = [], [], set()

    def add_device(name, text, kernel=None):
        unit, obj = work / f'{name}.cpp', work / f'{name}.o'
        unit.write_text(text)
        units.append((device_flags, unit, obj))
        objects = [str(obj)]
        if kernel is not None:
            sdk_objects.add(kernel)
            objects.append(str(kernel))
        links.append([str(compiler / 'ld.lld'), '-m', 'aicorelinux', '-Ttext=0', '-static',
                      '--no-undefined', *objects, '-o', str(work / f'{name}.bin')])

    for dtype, sdk_dtype in (('bfloat16', 'BFP16'), ('float32', 'FP32')):
        entry = f'mk_sdk_allgather_{dtype}'
        text = templates[source / 'client.cpp.in'].decode()
        add_device(dtype, text.replace('SDK_DTYPE', f'AscendC::HCCL_DATA_TYPE_{sdk_dtype}')
                   .replace('SDK_GLOBAL', entry).replace('SDK_CHILD', f'{entry}_impl'))
        for scheme in ('oneshot', 'twoshot'):
            suffix = f'{scheme}_{dtype}'
            kernel = cann / 'lib64' / f'hccl_ar_superkernel_mesh_1d_{suffix}_v2.o'
            if kernel.is_file():
                entry = f'mk_sdk_allreduce_{suffix}'
                text = templates[source / 'allreduce.cpp.in'].decode()
                add_device(f'allreduce_{suffix}', text
                           .replace('SDK_IMPLEMENTATION', f'sk_allreduce_mesh_1d_{suffix}')
                           .replace('SDK_GLOBAL', entry).replace('SDK_CHILD', f'{entry}_impl'), kernel)
    add_device('p2p_allreduce_bfloat16', templates[source / 'p2p_allreduce.cpp.in'].decode())
    platform_dir = cann / arch
    host_includes = [cann / 'pkg_inc', cann / 'include', platform_dir / 'pkg_inc', platform_dir / 'include',
                     platform_dir / 'include/hcomm', platform_dir / 'asc/include', sdk / 'tiling', sdk, sdk / 'lib']
    host_flags = [shutil.which('g++'), '-fPIC', '-std=c++17', '-O2', '-D_GLIBCXX_USE_CXX11_ABI=0',
                  *[f'-I{p}' for p in host_includes]]
    if host_flags[0] is None:
        raise RuntimeError('SDK communication adapters require g++')
    objects = []
    for name in ('tiling', 'mc2_resource', 'replay_service', 'p2p_ipc'):
        obj = work / f'{name}.o'
        units.append((host_flags, source / f'{name}.cpp', obj))
        objects.append(str(obj))
    links.append([host_flags[0], '-shared', *objects, '-Wl,--no-as-needed',
                  str(cann / 'lib64/libtiling_api.a'), f'-L{cann / "lib64"}',
                  '-lhccl', '-lhcomm', '-lascendcl', '-lruntime', '-lplatform', '-lregister',
                  '-lgraph_base', '-lascendalog', '-lc_sec', '-ldl', f'-Wl,-rpath,{cann / "lib64"}',
                  '-o', str(work / 'host.so')])
    return units, links, sdk_objects


def _dependencies(path, work):
    # GCC and Clang depfiles use Make escaping, including $$ for a literal $.
    target, separator, body = path.read_text().replace('\\\n', '').partition(':')
    if not separator or target.strip() != 'mk_sdk':
        raise RuntimeError(f'Invalid SDK compiler dependency file: {path}')
    words = re.findall(r'(?:\\[\s#]|[^\s])+', body)
    def unescape(match):
        slashes, character = match.groups()
        count = len(slashes) // 2 if character.isspace() else len(slashes) - 1
        return '\\' * count + character

    paths = {Path(re.sub(r'(\\+)([\s#])', unescape, word).replace('$$', '$')).absolute()
             for word in words}
    return {path for path in paths if work not in path.parents}


def _fingerprint(paths, snapshots=None):
    snapshots = snapshots or {}
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(b'\0')
        digest.update(snapshots[path] if path in snapshots else path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def _valid_artifacts(root, names):
    try:
        artifacts = json.loads((root / 'artifacts.json').read_text())
        return (isinstance(artifacts, dict) and set(artifacts) == set(names)
                and all(hashlib.sha256((root / name).read_bytes()).hexdigest() == artifacts[name]
                        for name in names))
    except (OSError, ValueError):
        return False


def _fast_cache_key(cann, source, templates, sdk_objects, units, links):
    digest = hashlib.sha256(f'{cann}:{_arch_prefix()}'.encode())
    watched = (
        set(templates)
        | {source / f'{name}.cpp' for name in ('tiling', 'mc2_resource', 'replay_service', 'p2p_ipc')}
        | {Path(__file__)}
        | set(sdk_objects)
        | {p for p in (cann / 'compiler/version.info', cann / 'opp/version.info') if p.is_file()}
    )
    for path in sorted(watched):
        digest.update(str(path).encode())
        digest.update(b'\0')
        digest.update(templates[path] if path in templates else path.read_bytes())
        digest.update(b'\0')
    tools = {Path(flags[0]) for flags, _, _ in units} | {Path(command[0]) for command in links}
    for path in sorted(tools | {cann / 'lib64/libtiling_api.a'}):
        stat = path.stat()
        digest.update(f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    return digest.hexdigest()[:24]


def _lookup_fast_cache(cache, fast_key, names):
    try:
        index = json.loads((cache / 'fast_index.json').read_text())
        entry = index.get(fast_key) if isinstance(index, dict) else None
        if isinstance(entry, str):
            root = cache / entry
            if _valid_artifacts(root, names):
                return root
    except (OSError, ValueError):
        pass
    return None


def _record_fast_cache(cache, fast_key, root_name):
    index_path = cache / 'fast_index.json'
    try:
        index = json.loads(index_path.read_text())
        if not isinstance(index, dict):
            index = {}
    except (OSError, ValueError):
        index = {}
    index[fast_key] = root_name
    tmp = cache / f'.fast_index.{os.getpid()}.tmp'
    try:
        tmp.write_text(json.dumps(index, indent=2))
        tmp.replace(index_path)
    except OSError:
        tmp.unlink(missing_ok=True)


def build_sdk_hccl(home, cann):
    cann = Path(cann).resolve()
    source = Path(__file__).with_name('sources')
    cache = Path(home).resolve() / 'native_hccl'
    cache.mkdir(parents=True, exist_ok=True)
    lockfree = _lockfree_cache()
    environment = _compiler_env()
    with tempfile.TemporaryDirectory(prefix='dependencies-', dir=cache) as temporary:
        work = Path(temporary)
        templates = {path: path.read_bytes() for path in
                     (source / 'client.cpp.in', source / 'allreduce.cpp.in',
                      source / 'p2p_allreduce.cpp.in')}
        units, links, sdk_objects = _build_plan(source, cann, work, templates)
        names = tuple(Path(command[-1]).name for command in links)
        fast_key = _fast_cache_key(cann, source, templates, sdk_objects, units, links)
        if lockfree:
            cached_root = _lookup_fast_cache(cache, fast_key, names)
            if cached_root is not None:
                return cached_root
        commands, dependencies = [], set()
        with (work / 'build.log').open('w') as log:
            def run(command):
                commands.append(command)
                _run_sdk_command(command, log=log, cache=cache, work=work, env=environment)

            # -M includes implicit system headers as well as SDK transitive headers.
            # Use the same architecture, macros and include ordering as compilation;
            # scanning again also detects newly added headers shadowing older ones.
            for flags, unit, obj in units:
                depfile = obj.with_suffix('.scan.d')
                run([*flags, '-M', '-MT', 'mk_sdk', '-MF', str(depfile), str(unit)])
                dependencies.update(_dependencies(depfile, work))
            inputs = dependencies | sdk_objects | templates.keys() | {Path(__file__)}
            inputs.update(path for path in (cann / 'compiler/version.info', cann / 'opp/version.info')
                          if path.is_file())
            fingerprint = _fingerprint(inputs, templates)
            digest = hashlib.sha256((str(cann) + fingerprint).encode())
            tools = {Path(flags[0]) for flags, _, _ in units} | {Path(command[0]) for command in links}
            for path in sorted(tools | {cann / 'lib64/libtiling_api.a'}):
                stat = path.stat()
                digest.update(f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
            root = cache / digest.hexdigest()[:24]
            if lockfree and _valid_artifacts(root, names):
                _record_fast_cache(cache, fast_key, root.name)
                return root
            root.mkdir(exist_ok=True)
            with (root / 'build.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if _fingerprint(inputs) != fingerprint:
                    raise RuntimeError('SDK compilation dependencies changed while waiting; retry the build')
                if _valid_artifacts(root, names):
                    _record_fast_cache(cache, fast_key, root.name)
                    return root
                compiled_dependencies = set()
                for flags, unit, obj in units:
                    depfile = obj.with_suffix('.compile.d')
                    run([*flags, '-MD', '-MT', 'mk_sdk', '-MF', str(depfile),
                         '-c', str(unit), '-o', str(obj)])
                    compiled_dependencies.update(_dependencies(depfile, work))
                for command in links:
                    run(command)
                if compiled_dependencies != dependencies or _fingerprint(inputs) != fingerprint:
                    raise RuntimeError('SDK compilation dependencies changed during the build; retry the build')
                artifacts = {name: hashlib.sha256((work / name).read_bytes()).hexdigest() for name in names}
                for name in names:
                    (work / name).replace(root / name)
                (root / 'commands.json').write_text(json.dumps(commands, indent=2))
                (root / 'dependencies.json').write_text(json.dumps(sorted(map(str, dependencies)), indent=2))
                log.flush()
                shutil.copyfile(work / 'build.log', root / 'build.log')
                metadata = work / 'artifacts.json'
                metadata.write_text(json.dumps(artifacts, indent=2))
                metadata.replace(root / metadata.name)
                _record_fast_cache(cache, fast_key, root.name)
    return root


def build_p2p_twoshot(home, cann):
    """Build and cache the opt-in P2P Direct-Push TwoShot binary in ``native_hccl_twoshot``."""
    cann = Path(cann).resolve()
    source = Path(__file__).with_name('sources')
    template_path = source / 'p2p_allreduce_twoshot.cpp.in'
    if not template_path.is_file():
        return None
    cache = Path(home).resolve() / 'native_hccl_twoshot'
    cache.mkdir(parents=True, exist_ok=True)
    lockfree = _lockfree_cache()
    environment = _compiler_env()
    _, _, compiler, device_flags = _device_toolchain(cann)
    bin_name = 'p2p_allreduce_push_twoshot_bfloat16.bin'
    with tempfile.TemporaryDirectory(prefix='twoshot-', dir=cache) as temporary:
        work = Path(temporary)
        raw = template_path.read_bytes()
        unit, obj = work / 'p2p_allreduce_push_twoshot_bfloat16.cpp', work / 'p2p_allreduce_push_twoshot_bfloat16.o'
        unit.write_text(raw.decode())
        link = [str(compiler / 'ld.lld'), '-m', 'aicorelinux', '-Ttext=0', '-static',
                '--no-undefined', str(obj), '-o', str(work / bin_name)]
        with (work / 'build.log').open('w') as log:
            depfile = obj.with_suffix('.scan.d')
            _run_sdk_command([*device_flags, '-M', '-MT', 'mk_sdk', '-MF', str(depfile), str(unit)],
                             log=log, cache=cache, work=work, env=environment)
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
                _run_sdk_command([*device_flags, '-MD', '-MT', 'mk_sdk', '-MF', str(cdep), '-c', str(unit), '-o', str(obj)],
                                 log=log, cache=cache, work=work, env=environment)
                _run_sdk_command(link, log=log, cache=cache, work=work, env=environment)
                if _dependencies(cdep, work) != dependencies or _fingerprint(inputs) != fingerprint:
                    raise RuntimeError('TwoShot compilation dependencies changed during the build; retry the build')
                artifacts = {bin_name: hashlib.sha256((work / bin_name).read_bytes()).hexdigest()}
                (work / bin_name).replace(root / bin_name)
                metadata = work / 'artifacts.json'
                metadata.write_text(json.dumps(artifacts, indent=2))
                metadata.replace(root / metadata.name)
    return root / bin_name
