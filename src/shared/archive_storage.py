"""Immutable archive stores; S3 credentials use boto3's standard provider chain.

Conditional writes follow the S3 PutObject contract: IfNoneMatch='*', verify
412 races, and retry 409 conflicts. No adapter exposes a deletion operation.
"""
from pathlib import Path


def _safe_key(key, *, prefix=False):
    if not isinstance(key, str):
        raise ValueError('Archive key must be a string')
    value = key[:-1] if prefix and key.endswith('/') else key
    if prefix and not key:
        return key
    if (not value or '\\' in value or any(ord(c) < 32 or ord(c) == 127 for c in value)
            or any(part in ('', '.', '..') for part in value.split('/'))):
        raise ValueError('Unsafe archive key')
    return key


def _error_code(exc):
    response = getattr(exc, 'response', {})
    return str(response.get('Error', {}).get('Code', ''))


def _verify(actual, expected):
    if actual != expected:
        raise ValueError('Archive content collision or failed write verification')


class S3Store:
    """An immutable namespace in an existing S3-compatible bucket.

    Client injection keeps offline tests independent of boto3. A successful put
    includes a read-back verification; auth/transport failures never mean absent.
    """
    def __init__(self, bucket, prefix='macro-forecast-archive', endpoint_url=None, client=None):
        if not isinstance(bucket, str) or not bucket.strip():
            raise ValueError('Archive bucket is required')
        _safe_key(prefix, prefix=True)
        self.bucket = bucket
        self.prefix = prefix.rstrip('/')
        if client is None:
            import boto3
            client = boto3.client('s3', endpoint_url=endpoint_url)
        self.client = client

    def _key(self, key):
        _safe_key(key)
        return f'{self.prefix}/{key}' if self.prefix else key

    def get(self, key):
        remote = self._key(key)
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=remote)
        except Exception as exc:
            # NoSuchBucket, AccessDenied and ambiguous transport failures propagate.
            if _error_code(exc) in ('NoSuchKey', '404', 'NotFound'):
                return None
            raise
        body = response['Body']
        try:
            return body.read()
        finally:
            body.close()

    def put(self, key, data):
        remote = self._key(key)
        if not isinstance(data, bytes):
            raise TypeError('Archive payload must be bytes')
        existing = self.get(key)
        if existing is not None:
            _verify(existing, data)
            return
        for attempt in range(3):
            try:
                self.client.put_object(Bucket=self.bucket, Key=remote, Body=data, IfNoneMatch='*')
            except Exception as exc:
                code = _error_code(exc)
                if code in ('412', 'PreconditionFailed'):
                    _verify(self.get(key), data)
                    return
                if code in ('409', 'ConditionalRequestConflict'):
                    existing = self.get(key)
                    if existing is not None:
                        _verify(existing, data)
                        return
                    if attempt < 2:
                        continue
                raise
            _verify(self.get(key), data)
            return

    def keys(self, prefix=''):
        _safe_key(prefix, prefix=True)
        base = f'{self.prefix}/' if self.prefix else ''
        requested = base + prefix
        result = []
        paginator = self.client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=self.bucket, Prefix=requested):
            for item in page.get('Contents', []):
                remote = item['Key']
                if not remote.startswith(requested):
                    raise ValueError('Archive listing escaped requested prefix')
                relative = remote[len(base):]
                _safe_key(relative)
                result.append(relative)
        return sorted(set(result))


class FileStore:
    """Offline immutable store rooted in a caller-selected directory."""
    def __init__(self, root):
        self.root = Path(root).resolve()

    def _path(self, key):
        _safe_key(key)
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Archive key escaped filesystem root')
        return path

    def get(self, key):
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            return None

    def put(self, key, data):
        from shared.forecast_archive import _put_immutable
        if not isinstance(data, bytes):
            raise TypeError('Archive payload must be bytes')
        path = self._path(key)
        _put_immutable(path, data)
        _verify(path.read_bytes(), data)

    def keys(self, prefix=''):
        _safe_key(prefix, prefix=True)
        result = []
        for path in self.root.rglob('*'):
            key = path.relative_to(self.root).as_posix()
            if key.startswith(prefix) and path.is_file():
                self._path(key)  # reject symlinks outside the configured root
                result.append(key)
        return sorted(result)
