"""CANNJudge project packaging. Only editable source files enter submissions."""

import hashlib
import io
import json
import re
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

MANIFEST = '.cannjudge-project.json'
PROTECTED_KERNEL_FILES = {'main.asc', 'judge.asc', 'data_utils.h'}
KERNEL_NAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*\.(asc|h)\Z')


def relative_path(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value or '\0' in value:
        raise ValueError('Invalid project file path')
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in ('', '.', '..') for p in value.split('/')):
        raise ValueError('Project file path must reside within the project directory')
    return path.as_posix()


def template_files(template):
    data = template.get('data', template)
    items = data.get('files', [])
    if not isinstance(items, list):
        raise ValueError('Invalid template files format')
    result = {}
    for item in items:
        path = relative_path(item.get('path') or item.get('key'))
        if path.casefold() in {key.casefold() for key in result}:
            raise ValueError('Template contains duplicate file paths')
        if not isinstance(item.get('content'), str):
            raise ValueError('Template file is missing text content')
        result[path] = dict(item, path=path, editable=item.get('editable') is not False)
    return result


def _write_project_manifest(staged_project, problem, template):
    files = template_files(template or {})
    (staged_project / MANIFEST).write_text(json.dumps({
        'version': 1, 'problem_id': problem['_id'],
        'code_template': problem.get('code_template'),
        'files': [{'path': path, 'editable': item['editable'],
                   'sha256': hashlib.sha256(item['content'].encode('utf-8')).hexdigest()}
                  for path, item in files.items()],
    }, ensure_ascii=False, indent=2), encoding='utf-8')


def _publish_package(content, package, staged_project, destination):
    if destination.exists() or package.exists():
        raise ValueError('Output directory already contains project or project.zip; please choose a new directory to avoid overwriting code')
    created_package = False
    try:
        with package.open('xb') as stream:
            created_package = True
            stream.write(content)
        staged_project.rename(destination)
    except BaseException:
        if created_package:
            package.unlink(missing_ok=True)
        raise


def extract_package(content, output_dir, problem=None, template=None):
    output = Path(output_dir)
    destination = output / 'project'
    package = output / 'project.zip'
    if destination.exists() or package.exists():
        raise ValueError('Output directory already contains project or project.zip; please choose a new directory to avoid overwriting code')
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        total = 0
        seen = set()
        for info in archive.infolist():
            path = relative_path(info.filename.rstrip('/'))
            if path.casefold() in seen:
                raise ValueError('Archive contains duplicate file paths')
            seen.add(path.casefold())
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Symbolic links are not permitted in the archive')
            total += info.file_size
            if total > 256 * 1024 * 1024:
                raise ValueError('Extracted project exceeds 256 MiB; please inspect the downloaded archive manually')
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.cannjudge-', dir=output) as staging_dir:
            staged_project = Path(staging_dir) / 'project'
            staged_project.mkdir()
            archive.extractall(staged_project)
            if problem is not None:
                _write_project_manifest(staged_project, problem, template)
            _publish_package(content, package, staged_project, destination)
    return str(destination)


def locate_root(project_dir, required_paths):
    base = Path(project_dir).resolve()
    if not base.is_dir():
        raise ValueError('Project directory does not exist')
    candidates = [base, base / 'code', base / 'project', base / 'project' / 'code']
    candidates.extend(p for p in base.iterdir() if p.is_dir() and not p.is_symlink())
    matches = []
    for candidate in dict.fromkeys(candidates):
        if all((candidate / p).is_file() for p in required_paths):
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError('No unique project root directory found; please point to the directory containing all editable template files')
    return matches[0]


def read_source(root, name):
    path = root / relative_path(name)
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Source file escapes the project directory: {name}')
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError(f'Source file is too large: {name}')
    return path.read_text(encoding='utf-8-sig')


def collect_kernel_files(project_dir, template, problem_id):
    items = template_files(template)
    required = [p for p, item in items.items() if item['editable']]
    if not required:
        raise ValueError('Kernel template has no editable files; aborting submission')
    base = Path(project_dir).resolve()
    for manifest in (base / MANIFEST, base.parent / MANIFEST):
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding='utf-8')).get('problem_id') != problem_id:
                raise ValueError('Project problem ID does not match the submission target')
    root = locate_root(base, required)
    for name, item in items.items():
        if not item['editable'] and (root / name).is_file():
            # Newline normalization permits Git/Windows checkouts.
            if read_source(root, name).replace('\r\n', '\n') != item['content'].replace('\r\n', '\n'):
                raise ValueError(f'Platform read-only template file has been modified: {name}')
    names = set(required)
    for path in root.iterdir():
        if path.name in items or not path.is_file():
            continue
        if path.name in PROTECTED_KERNEL_FILES:
            raise ValueError(f'Adding evaluation framework files is prohibited: {path.name}')
        if path.suffix.lower() in {'.asc', '.h'}:
            if len(path.name) > 128 or not KERNEL_NAME.fullmatch(path.name):
                raise ValueError(f'Unsupported kernel filename: {path.name}')
            names.add(path.name)
    files = []
    for name in sorted(names):
        if name in PROTECTED_KERNEL_FILES:
            raise ValueError(f'Submitting evaluation framework files is prohibited: {name}')
        if not KERNEL_NAME.fullmatch(name) or len(name) > 128:
            raise ValueError(f'Kernel source files must be .asc or .h files in the root directory: {name}')
        content = read_source(root, name)
        if not content.strip():
            raise ValueError(f'Editable source file is empty: {name}')
        files.append({'path': name, 'content': content})
    return files


def collect_registry_files(project_dir):
    root = Path(project_dir).resolve()
    if (root / 'code').is_dir():
        root /= 'code'
    patterns = {'tiling_h': 'op_kernel/*_tiling.h', 'tiling_key_h': 'op_kernel/tiling_key_*.h',
                'host_cpp': 'op_host/*.cpp', 'kernel_cpp': 'op_kernel/*.cpp'}
    result = {}
    for key, pattern in patterns.items():
        matches = sorted(root.glob(pattern))
        if key == 'kernel_cpp':
            matches = [p for p in matches if '_tiling' not in p.name]
        if not matches and key == 'tiling_key_h':
            result[key] = ''
        elif len(matches) != 1:
            raise ValueError(f'Legacy project {key} must have a unique matching file, found {len(matches)}')
        else:
            result[key] = read_source(root, matches[0].relative_to(root).as_posix())
    return result
