"""Dataset manifest and split isolation checks."""
import csv
import hashlib
import posixpath
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from .config import ROOT, LABELS

FIELDS = ['video_id', 'class_name', 'split', 'video_path', 'youtube_url', 'subject_id', 'session_id', 'camera_angle', 'start_s', 'end_s', 'notes']
SPLITS = {'train', 'val', 'test'}
METADATA_FIELDS = ('subject_id', 'session_id')
SOURCE_FIELDS = ('source_id', 'source_url')


def has_metadata(value):
    return bool(value) and not value.upper().startswith('FILL_')


def missing_metadata(rows):
    return {
        row['video_id']: [key for key in METADATA_FIELDS if not has_metadata(row[key])]
        for row in rows
        if not all(has_metadata(row[key]) for key in METADATA_FIELDS)
    }


def _url_identity(url):
    parts = urlsplit(url)
    host = (parts.hostname or '').lower().removeprefix('www.')
    path = parts.path.rstrip('/')
    segments = path.strip('/').split('/')
    query = parse_qs(parts.query)
    video_id = ''
    if host == 'youtu.be':
        video_id = segments[0]
    elif host in {'youtube.com', 'm.youtube.com', 'youtube-nocookie.com'}:
        if path == '/watch':
            video_id = query.get('v', [''])[0]
        elif len(segments) == 2 and segments[0] in {'shorts', 'embed', 'live', 'v'}:
            video_id = segments[1]
    if video_id:
        return ('youtube', video_id)
    if not host or parts.scheme not in {'http', 'https'}:
        raise ValueError(f'Invalid source URL: {url}')
    # Retain parameters that may identify different videos on the same page.
    query = tuple(sorted((key, tuple(values)) for key, values in query.items()
                         if not key.lower().startswith('utm_')))
    return ('url', host, parts.port, path, query)


def _check_sources(rows, mapping_path):
    mapped_sources = defaultdict(set)
    if mapping_path.is_file():
        with mapping_path.open(newline='', encoding='utf-8-sig') as f:
            for item in csv.DictReader(f):
                source = item['source'].strip()
                if has_metadata(source) and item['project_path'].strip():
                    path = (ROOT / item['project_path'].strip()).resolve()
                    mapped_sources[path].add(source)

    seen = {}
    hashes = {}
    no_source = []
    no_file = []
    for row in rows:
        path = (ROOT / row['video_path']).resolve() if row['video_path'] else None
        source_keys = {_url_identity(row[field]) for field in ('youtube_url', 'source_url')
                       if has_metadata(row.get(field, ''))}
        if has_metadata(row.get('source_id', '')):
            source_keys.add(('source ID', row['source_id']))
        for source in mapped_sources.get(path, ()):
            key = (_url_identity(source) if source.lower().startswith(('http://', 'https://'))
                   else ('mapped original', posixpath.normpath(source.replace('\\', '/'))))
            source_keys.add(key)
        if not source_keys:
            no_source.append(row['video_id'])
        if path is not None:
            source_keys.add(('local path', path))
        if path is not None and path.is_file():
            if path not in hashes:
                sha256 = hashlib.sha256()
                with path.open('rb') as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b''):
                        sha256.update(chunk)
                hashes[path] = sha256.hexdigest()
            source_keys.add(('SHA-256', hashes[path]))
        else:
            no_file.append(row['video_id'])
        for key in sorted(source_keys, key=str):
            previous = seen.setdefault(key, row)
            if previous['split'] != row['split']:
                raise ValueError(f'Same source video appears in multiple splits ({key[0]}): '
                                 f'{previous["video_id"]} ({previous["split"]}) and '
                                 f'{row["video_id"]} ({row["split"]})')
    if no_source:
        warnings.warn('Original video identity unavailable; edited copies cannot be ruled out for: '
                      + ', '.join(no_source), stacklevel=3)
    if no_file:
        warnings.warn(f'Local file hashes unavailable for {len(no_file)} videos.', stacklevel=3)


def template_rows():
    rows = []
    for class_name in ['squat', 'lunge', 'hip_hinge']:
        for split, count in [('train', 5), ('val', 1), ('test', 2)]:
            for n in range(1, count + 1):
                vid = f'{class_name}_{split}_{n:02d}'
                rows.append(dict(video_id=vid, class_name=class_name, split=split,
                    video_path=f'data/videos/{class_name}/{split}_{n:02d}.mp4', youtube_url='',
                    subject_id='FILL_PERSON_ID', session_id='FILL_SESSION_ID',
                    camera_angle='FILL_ANGLE', start_s='', end_s='', notes=''))
    return rows


def write_template(path, force=False):
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f'{path} already exists. Edit it rather than overwriting.')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + list(SOURCE_FIELDS))
        writer.writeheader()
        writer.writerows(template_rows())
    return path


def load_manifest(path=None, splits=None):
    path = Path(path) if path else ROOT / 'data' / 'manifest.csv'
    if not path.exists():
        raise FileNotFoundError(f'Manifest missing: {path}. Run scripts/00_make_manifest.py')
    with open(path, newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        required_fields = set(FIELDS) - set(METADATA_FIELDS)
        if missing_fields := required_fields - set(rd.fieldnames or []):
            raise ValueError(f'Manifest columns missing: {missing_fields}')
        rows = [{k: (v or '').strip() for k, v in row.items()} for row in rd]
    ids = [r['video_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate video_id: avoid reusing a source clip across splits.')
    for r in rows:
        for key in METADATA_FIELDS:
            r.setdefault(key, '')
        if r['class_name'] not in LABELS or r['split'] not in SPLITS:
            raise ValueError(f'Invalid class or split: {r}')
        if not r['video_path'] and not r['youtube_url']:
            raise ValueError(f'Missing video_path/youtube_url: {r["video_id"]}')
        for key in ('start_s', 'end_s'):
            if r[key]:
                try: float(r[key])
                except ValueError as e: raise ValueError(f'Invalid {key} at {r["video_id"]}') from e
        if r['start_s'] and r['end_s'] and float(r['end_s']) <= float(r['start_s']):
            raise ValueError(f'end_s must follow start_s: {r["video_id"]}')
    _check_sources(rows, path.with_name('source_mapping.csv'))
    # Strict independent-person holdout for test, if IDs supplied.
    by_subject = defaultdict(set)
    for r in rows:
        if has_metadata(r['subject_id']):
            by_subject[r['subject_id']].add(r['split'])
    for subject, ss in by_subject.items():
        if 'test' in ss and ss != {'test'}:
            raise ValueError(f'Test performer also present in train/val: {subject} => {ss}')
        if 'val' in ss and 'train' in ss:
            raise ValueError(f'Validation performer also present in train: {subject}')
    # Avoid source recorded in same session crossing dataset partitions.
    by_session = defaultdict(set)
    for r in rows:
        k = (r['subject_id'], r['session_id'])
        if all(has_metadata(value) for value in k):
            by_session[k].add(r['split'])
    for session, ss in by_session.items():
        if len(ss) > 1:
            raise ValueError(f'Same person/recording session appears in multiple splits: {session}')
    counts = Counter((r['class_name'], r['split']) for r in rows)
    for c in LABELS:
        if counts[c, 'train'] < 5:
            raise ValueError(f'At least 5 independent training videos required for {c}; found {counts[c,"train"]}')
        if counts[c, 'val'] < 1:
            raise ValueError(f'At least 1 validation video required for {c}')
    missing = missing_metadata(rows)
    if missing:
        warnings.warn(f'Performer/session independence is not fully verified: '
                      f'{len(missing)}/{len(rows)} videos have unknown subject_id or session_id.',
                      stacklevel=2)
    return [r for r in rows if splits is None or r['split'] in splits]
