import io

import pytest

from shared.archive_storage import FileStore, S3Store


class S3Error(Exception):
    def __init__(self, code):
        self.response = {'Error': {'Code': code}}


class FakeClient:
    def __init__(self):
        self.objects = {}
        self.actions = []
        self.puts = []
        self.get_error = None
        self.corrupt = False
        self.pages = None

    def get_object(self, Bucket, Key):
        if self.get_error: raise S3Error(self.get_error)
        if Key not in self.objects: raise S3Error('NoSuchKey')
        return {'Body': io.BytesIO(self.objects[Key])}

    def put_object(self, **kwargs):
        self.puts.append(kwargs)
        assert kwargs['IfNoneMatch'] == '*'
        if self.actions:
            code, concurrent = self.actions.pop(0)
            if concurrent is not None: self.objects[kwargs['Key']] = concurrent
            raise S3Error(code)
        assert kwargs['Key'] not in self.objects
        self.objects[kwargs['Key']] = b'corrupt' if self.corrupt else kwargs['Body']

    def get_paginator(self, name):
        assert name == 'list_objects_v2'
        return self

    def paginate(self, **kwargs):
        self.list_arguments = kwargs
        return self.pages


def test_s3_write_verified_idempotent_and_collision_preserves_existing():
    client = FakeClient(); store = S3Store('bucket', client=client)
    assert store.get('records/a') is None
    store.put('records/a', b'one'); store.put('records/a', b'one')
    assert len(client.puts) == 1
    with pytest.raises(ValueError, match='collision'): store.put('records/a', b'two')
    assert store.get('records/a') == b'one'


@pytest.mark.parametrize('code', ['AccessDenied', 'NoSuchBucket', 'InternalError'])
def test_get_errors_never_turn_into_missing_objects_or_writes(code):
    client = FakeClient(); client.get_error = code
    store = S3Store('bucket', client=client)
    with pytest.raises(S3Error): store.put('a', b'one')
    assert not client.puts


@pytest.mark.parametrize('race_value', [b'one', b'two', None])
def test_conditional_412_race_requires_exact_existing_bytes(race_value):
    client = FakeClient(); client.actions = [('PreconditionFailed', race_value)]
    store = S3Store('bucket', client=client)
    if race_value == b'one': store.put('a', b'one')
    else:
        with pytest.raises(ValueError): store.put('a', b'one')
    assert len(client.puts) == 1


def test_409_retries_bounded_and_verifies_success():
    client = FakeClient(); client.actions = [('ConditionalRequestConflict', None)] * 2
    store = S3Store('bucket', client=client); store.put('a', b'one')
    assert len(client.puts) == 3 and store.get('a') == b'one'
    client = FakeClient(); client.actions = [('409', None)] * 4
    with pytest.raises(S3Error): S3Store('bucket', client=client).put('a', b'one')
    assert len(client.puts) == 3


def test_put_auth_failure_and_readback_corruption_are_errors():
    client = FakeClient(); client.actions = [('AccessDenied', None)]
    with pytest.raises(S3Error): S3Store('bucket', client=client).put('a', b'one')
    client = FakeClient(); client.corrupt = True
    with pytest.raises(ValueError): S3Store('bucket', client=client).put('a', b'one')


def test_pagination_returns_relative_keys_and_checks_remote_namespace():
    client = FakeClient(); store = S3Store('bucket', prefix='archive/', client=client)
    client.pages = [{'Contents': [{'Key': 'archive/blobs/b'}]}, {}, {'Contents': [{'Key': 'archive/blobs/a'}]}]
    assert store.keys('blobs/') == ['blobs/a', 'blobs/b']
    assert client.list_arguments == {'Bucket': 'bucket', 'Prefix': 'archive/blobs/'}
    client.pages = [{'Contents': [{'Key': 'archive-other/blobs/a'}]}]
    with pytest.raises(ValueError): store.keys('blobs/')


@pytest.mark.parametrize('key', ['', '/absolute', '../escape', 'a/../b', 'a//b', 'a/./b', 'a\\b', 'a\x00b', 'a/'])
def test_unsafe_keys_rejected_without_network(tmp_path, key):
    client = FakeClient()
    for store in [S3Store('bucket', client=client), FileStore(tmp_path)]:
        with pytest.raises(ValueError): store.put(key, b'one')
        with pytest.raises(ValueError): store.get(key)
    assert not client.puts


def test_filesystem_immutable_and_contained(tmp_path):
    store = FileStore(tmp_path / 'archive')
    assert store.get('a') is None
    store.put('blobs/a', b'one'); store.put('blobs/a', b'one')
    store.put('records/b', b'two')
    with pytest.raises(ValueError): store.put('blobs/a', b'two')
    assert store.keys('blobs/') == ['blobs/a']
    assert store.keys() == ['blobs/a', 'records/b']
    outside = tmp_path / 'outside'; outside.mkdir()
    (store.root / 'link').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError): store.put('link/escape', b'bad')
    assert not list(outside.iterdir())


@pytest.mark.parametrize('conditional_race', [False, True])
def test_real_sdk_conditional_put_and_missing_key_contract(conditional_race):
    """Validate actual SDK shapes and ClientError handling without network/credentials."""
    boto3 = pytest.importorskip('boto3')
    from botocore.response import StreamingBody
    from botocore.stub import Stubber

    client = boto3.client('s3', region_name='us-east-1',
                          aws_access_key_id='offline-test-key',
                          aws_secret_access_key='offline-test-secret')
    store = S3Store('test-archive-bucket', client=client)
    request = {'Bucket': 'test-archive-bucket', 'Key': 'macro-forecast-archive/records/test.json'}
    payload = b'{"archive":"test"}'
    with Stubber(client) as stub:
        stub.add_client_error('get_object', service_error_code='NoSuchKey',
                              http_status_code=404, expected_params=request)
        put_request = dict(request, Body=payload, IfNoneMatch='*')
        if conditional_race:
            stub.add_client_error('put_object', service_error_code='PreconditionFailed',
                                  http_status_code=412, expected_params=put_request)
        else:
            stub.add_response('put_object', {}, put_request)
        stub.add_response('get_object',
                          {'Body': StreamingBody(io.BytesIO(payload), len(payload)),
                           'ContentLength': len(payload)}, request)
        store.put('records/test.json', payload)
        stub.assert_no_pending_responses()
    client.close()
