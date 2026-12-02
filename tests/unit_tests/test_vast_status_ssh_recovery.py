"""Regression coverage for recovering Vast SSH endpoint metadata."""

from unittest import mock

import pytest

from sky import backends
from sky import clouds
from sky import global_user_state
from sky import resources as resources_lib
from sky.backends import backend_utils
from sky.provision import common as provision_common
from sky.utils import status_lib


@pytest.mark.parametrize(
    ('runtime_ready', 'yaml_available', 'ssh_port', 'cached_ip', 'recovered'), [
        (True, True, 35682, None, True),
        (False, True, 35682, None, False),
        (True, False, 35682, None, False),
        (True, True, None, None, False),
        (True, True, None, 'ssh6.vast.ai', False),
    ],
    ids=[
        'ready', 'interrupted-launch', 'missing-yaml', 'missing-port',
        'cached-host-without-port'
    ])
def test_vast_status_refresh_recovers_complete_ssh_endpoint(
        monkeypatch, runtime_ready, yaml_available, ssh_port, cached_ip,
        recovered):
    """Restore the SSH endpoint only after a completed Vast launch."""
    handle = backends.CloudVmRayResourceHandle(
        cluster_name='vlm-vast',
        cluster_name_on_cloud='vlm-vast-c648fa60',
        cluster_yaml='/fake/cluster.yaml',
        launched_nodes=1,
        launched_resources=resources_lib.Resources(
            cloud=clouds.Vast(),
            instance_type='vastv2-1x-A100_PCIE-40960-96-96557'),
    )
    handle.provision_runtime_metadata = (
        provision_common.ProvisionRuntimeMetadata(
            has_ray=False,
            has_skylet=runtime_ready,
            has_job_queue=runtime_ready,
            ssh_available=runtime_ready,
        ))
    if cached_ip is not None:
        handle.stable_internal_external_ips = [('10.0.0.2', cached_ip)]
    record = {
        'handle': handle,
        'status': (status_lib.ClusterStatus.UP
                   if runtime_ready else status_lib.ClusterStatus.INIT),
        'cluster_hash': 'test-hash',
        'autostop': -1,
        'to_down': False,
    }
    cluster_info = provision_common.ClusterInfo(
        instances={
            '50475683': [
                provision_common.InstanceInfo(
                    instance_id='50475683',
                    internal_ip='10.0.0.2',
                    external_ip='ssh6.vast.ai',
                    ssh_port=ssh_port,
                    tags={},
                    node_name='50475683',
                )
            ]
        },
        head_instance_id='50475683',
        provider_name='vast',
        provider_config={},
    )

    monkeypatch.setattr(
        backend_utils,
        '_query_cluster_status_via_cloud_api',
        lambda *_args, **_kwargs:
        {'50475683': (status_lib.ClusterStatus.UP, None)},
    )
    monkeypatch.setattr(backend_utils.provision_lib, 'get_cluster_info',
                        lambda *_args, **_kwargs: cluster_info)
    monkeypatch.setattr(
        global_user_state, 'get_cluster_yaml_str', lambda *_args, **_kwargs:
        ('cluster_name: vlm-vast-c648fa60\n'
         'provider:\n'
         '  module: sky.provision.vast' if yaml_available else None))
    monkeypatch.setattr(backend_utils.ExternalFailureSource, 'get',
                        lambda **_kwargs: None)
    monkeypatch.setattr(backend_utils, 'get_backend_from_handle',
                        lambda *_args, **_kwargs: mock.Mock())
    monkeypatch.setattr(global_user_state, 'add_cluster_event',
                        lambda *_args, **_kwargs: None)
    persist_cluster = mock.Mock()
    monkeypatch.setattr(global_user_state, 'add_or_update_cluster',
                        persist_cluster)
    monkeypatch.setattr(global_user_state, 'get_cluster_from_name',
                        lambda *_args, **_kwargs: record)

    backend_utils._update_cluster_status('vlm-vast',
                                         record,
                                         retry_if_missing=False)

    assert persist_cluster.call_args.kwargs['ready'] is recovered
    assert handle.head_ip == ('ssh6.vast.ai' if recovered else cached_ip)
    assert handle.cached_external_ssh_ports == ([35682] if recovered else None)
