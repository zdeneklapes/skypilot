"""Tests for Vast provisioning failure handling."""
# pylint: disable=protected-access

import logging
import traceback
from unittest import mock

import pytest
import requests

from sky import exceptions
from sky.provision import common
from sky.provision.vast import instance as vast_instance
from sky.provision.vast import utils as vast_utils
from sky.utils import common_utils
from sky.utils import resources_utils
from sky.utils import status_lib
from sky.utils import yaml_utils

_A100_INSTANCE_TYPE = 'vastv2-1x-A100-81920-4-8192'
_GB10_INSTANCE_TYPE = 'vastv2-1x-GB10-121856-20-124608'


def _instance(instance_id: str,
              status: str,
              ssh_port=None,
              machine_id=None,
              status_msg=None,
              name='test-head',
              gpu_name='A100',
              num_gpus=1,
              gpu_ram=81920):
    return {
        'id': instance_id,
        'name': name,
        'status': status,
        'ssh_host': 'ssh1.vast.ai' if ssh_port is not None else None,
        'ssh_port': ssh_port,
        'machine_id': machine_id,
        'status_msg': status_msg,
        'gpu_name': gpu_name,
        'num_gpus': num_gpus,
        'gpu_ram': gpu_ram,
    }


def _provision_config() -> common.ProvisionConfig:
    return common.ProvisionConfig(
        provider_config={'provision_timeout': 30},
        authentication_config={},
        docker_config={},
        node_config={
            'ImageId': 'vastai/base:0.0.2',
            'InstanceType': _A100_INSTANCE_TYPE,
            'DiskSize': 30,
            'Preemptible': False,
        },
        count=1,
        tags={},
        resume_stopped_nodes=False,
        ports_to_open_on_launch=None,
    )


def _launch_vast(network_tier: resources_utils.NetworkTier,
                 reliable_hosts: bool = False,
                 instance_type: str = _A100_INSTANCE_TYPE) -> str:
    return vast_utils.launch(
        name='test-head',
        instance_type=instance_type,
        region='US',
        disk_size=30,
        image_name='vastai/base:0.0.2',
        ports=None,
        preemptible=False,
        secure_only=False,
        reliable_hosts=reliable_hosts,
        network_tier=network_tier,
    )


def _mock_vast_sdk(monkeypatch):
    sdk = mock.MagicMock()
    sdk.search_offers.return_value = [{
        'id': 1,
        'machine_id': 2,
        'gpu_name': 'A100',
        'num_gpus': 1,
        'gpu_ram': 81920,
        'cpu_cores': 4,
        'cpu_ram': 8192,
        'disk_space': 30,
        'geolocation': 'US',
        'dph_total': 0.4,
        'reliability': 0.99,
        'verification': 'verified',
        'datacenter': True,
        'hosting_type': 1,
        'inet_down': 1000,
        'inet_up': 1000,
        'rentable': True,
        'rented': False,
        'external': False,
    }]
    sdk.create_instance.return_value = {'new_contract': '3'}
    sdk.show_instance.return_value = {
        'id': '3',
        'gpu_name': 'A100',
        'num_gpus': 1,
        'gpu_ram': 81920,
    }
    monkeypatch.setattr(vast_utils.vast, 'vast', lambda: sdk)
    return sdk


@pytest.mark.parametrize(('contract_gpu', 'count', 'memory', 'accepted'), [
    ('GB10', 1, None, True),
    ('GB10', 1, 0, True),
    ('GB10', 1, False, False),
    ('GB10', 1, float('inf'), False),
    ('GB10', 1, 92160, False),
    ('GB10', 1.5, 0, False),
    ('GB10', 2, 0, False),
    ('RTX 5090', 1, 0, False),
])
def test_gb10_contract_defers_only_unknown_memory(monkeypatch, contract_gpu,
                                                  count, memory, accepted):
    """Rent a matching GB10 even when memory must be checked after boot."""
    sdk = _mock_vast_sdk(monkeypatch)
    sdk.search_offers.return_value[0].update(gpu_name='GB10',
                                             gpu_ram=121856,
                                             cpu_cores=20,
                                             cpu_ram=124608)
    sdk.show_instance.return_value.update(gpu_name=contract_gpu,
                                          num_gpus=count,
                                          gpu_ram=memory)

    if accepted:
        assert _launch_vast(resources_utils.NetworkTier.STANDARD,
                            instance_type=_GB10_INSTANCE_TYPE) == '3'
        sdk.destroy_instance.assert_not_called()
    else:
        with pytest.raises(exceptions.VastProvisioningError,
                           match='could not be verified'):
            _launch_vast(resources_utils.NetworkTier.STANDARD,
                         instance_type=_GB10_INSTANCE_TYPE)
        sdk.destroy_instance.assert_called_once_with(id='3')


def test_vast_remove_checks_provider_response(monkeypatch):
    """Treat an unsuccessful provider response as a failed cleanup."""
    sdk = _mock_vast_sdk(monkeypatch)
    sdk.destroy_instance.return_value = {'success': False}

    with pytest.raises(RuntimeError, match='did not destroy instance 3'):
        vast_utils.remove('3')


def test_vast_remove_accepts_already_destroyed_instance(monkeypatch):
    """Treat Vast's HTTP 404 response as completed cleanup."""
    sdk = _mock_vast_sdk(monkeypatch)
    response = requests.Response()
    response.status_code = 404
    sdk.destroy_instance.side_effect = requests.HTTPError(response=response)

    vast_utils.remove('3')


def test_vast_template_persists_network_tier(tmp_path):
    """Verify the Vast template passes the selected network tier to Ray."""
    output_path = tmp_path / 'vast-ray.yml'
    common_utils.fill_template(
        'vast-ray.yml.j2', {
            'cluster_name_on_cloud': 'test-cluster',
            'num_nodes': 1,
            'region': 'US',
            'secure_only': False,
            'reliable_hosts': False,
            'network_tier': 'best',
            'resolved_shape': True,
            'max_hourly_cost': 1.5,
            'provision_timeout': 1800,
            'docker_login_config': None,
            'create_instance_kwargs': {},
            'ssh_private_key': '/tmp/sky-key',
            'instance_type': _A100_INSTANCE_TYPE,
            'disk_size': 30,
            'image_id': 'vastai/base:0.0.2',
            'use_spot': False,
            'sky_ray_yaml_remote_path': '/tmp/ray.yaml',
            'sky_ray_yaml_local_path': '/tmp/ray.yaml',
            'sky_remote_path': '/tmp/sky',
            'sky_wheel_hash': 'wheel.whl',
            'sky_local_path': '/tmp/sky.whl',
            'credentials': {},
            'initial_setup_commands': [],
            'conda_installation_commands': '',
            'uv_installation_commands': '',
            'ray_skypilot_installation_commands': '',
            'copy_skypilot_templates_commands': '',
            'ssh_max_sessions_config': '',
        }, str(output_path))

    config = yaml_utils.read_yaml(str(output_path))
    assert config['provider']['network_tier'] == 'best'
    assert config['provider']['resolved_shape'] is True
    assert config['provider']['max_hourly_cost'] == 1.5


def test_launch_best_network_tier_filters_symmetric_bandwidth(monkeypatch):
    sdk = _mock_vast_sdk(monkeypatch)

    assert _launch_vast(resources_utils.NetworkTier.BEST) == '3'

    query = sdk.search_offers.call_args.kwargs['query']
    assert 'inet_down>=1000' in query
    assert 'inet_up>=1000' in query


def test_launch_standard_network_tier_preserves_reliable_host_filter(
        monkeypatch):
    sdk = _mock_vast_sdk(monkeypatch)

    _launch_vast(resources_utils.NetworkTier.STANDARD, reliable_hosts=True)

    query = sdk.search_offers.call_args.kwargs['query']
    assert query.count('inet_down>=1000') == 1
    assert 'inet_up>=1000' not in query


def test_launch_extracts_country_from_raw_catalog_region(monkeypatch):
    """Provisioning queries FR from raw catalog regions, never trailing EU."""
    sdk = _mock_vast_sdk(monkeypatch)
    sdk.search_offers.return_value[0]['geolocation'] = 'Paris, FR, EU'

    vast_utils.launch(
        name='test-head',
        instance_type=_A100_INSTANCE_TYPE,
        region='France, FR, EU',
        disk_size=30,
        image_name='vastai/base:0.0.2',
        ports=None,
        preemptible=False,
        secure_only=False,
    )

    query = sdk.search_offers.call_args.kwargs['query']
    assert 'geolocation=FR' in query
    assert 'geolocation=EU' not in query
    assert 'cpu_cores>=4' in query


def test_resolved_launch_requeries_exact_shape_without_hidden_defaults(
        monkeypatch):
    """Resolved provisioning accepts only the selected CPU/RAM shape."""
    sdk = _mock_vast_sdk(monkeypatch)
    sdk.search_offers.return_value[0].update({
        'cpu_cores': 16,
        'cpu_ram': 49152,
        'disk_space': 200,
        'dph_total': .7,
    })
    sdk.show_instance.return_value.update({
        'cpu_cores': 16,
        'cpu_ram': 49152,
    })

    result = vast_utils.launch(
        name='test-head',
        instance_type='vastv2-1x-A100-81920-16-49152',
        region='US',
        disk_size=200,
        image_name='vastai/base:0.0.2',
        ports=None,
        preemptible=False,
        secure_only=False,
        resolved_shape=True,
        max_hourly_cost=.8,
    )

    assert result == '3'
    query = sdk.search_offers.call_args.kwargs['query']
    assert 'cpu_cores=16' in query
    assert 'cpu_ram>=48' in query
    assert sdk.search_offers.call_args.kwargs == {
        'query': query,
        'order': 'dph_total',
        'type': 'on-demand',
        'storage': 200,
        'no_default': True,
    }


def test_resolved_launch_rejects_disappeared_exact_shape(monkeypatch):
    """A stale resolved shape raises the typed failover capacity error."""
    sdk = _mock_vast_sdk(monkeypatch)
    sdk.search_offers.return_value[0]['cpu_cores'] = 32

    with pytest.raises(exceptions.VastOfferUnavailableError):
        vast_utils.launch(
            name='test-head',
            instance_type='vastv2-1x-A100-81920-16-49152',
            region='US',
            disk_size=30,
            image_name='vastai/base:0.0.2',
            ports=None,
            preemptible=False,
            secure_only=False,
            resolved_shape=True,
        )

    sdk.create_instance.assert_not_called()


@pytest.mark.parametrize('registry_key', ['login', 'image_login'])
def test_launch_rejects_direct_registry_login_override_before_offer_query(
        monkeypatch, registry_key):
    sdk = _mock_vast_sdk(monkeypatch)

    with pytest.raises(ValueError, match='SKYPILOT_DOCKER'):
        vast_utils.launch(
            name='test-head',
            instance_type=_A100_INSTANCE_TYPE,
            region='US',
            disk_size=30,
            image_name='registry.example.com/team/image:latest',
            ports=None,
            preemptible=False,
            secure_only=False,
            reliable_hosts=False,
            network_tier=resources_utils.NetworkTier.STANDARD,
            private_docker_registry=True,
            login='-u registry-user -p registry-password registry.example.com',
            create_instance_kwargs={registry_key: 'direct-login'},
        )

    sdk.search_offers.assert_not_called()
    sdk.create_instance.assert_not_called()


def test_run_instances_rejects_whitespace_registry_credentials_before_wait(
        monkeypatch):
    configuration = _provision_config()
    configuration.provider_config['docker_login_config'] = {
        'username': 'registry user',
        'password': 'registry-password',
        'server': 'registry.example.com',
    }
    wait_for_pending_instances = mock.Mock(return_value={})
    monkeypatch.setattr(vast_instance, '_wait_for_no_pending_instances',
                        wait_for_pending_instances)
    monkeypatch.setattr(vast_utils, 'launch',
                        mock.Mock(return_value='instance-1'))
    monkeypatch.setattr(vast_instance, '_wait_for_instances_ready',
                        lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        vast_utils, 'list_instances',
        lambda: {'instance-1': _instance('instance-1', 'RUNNING')})

    with pytest.raises(ValueError, match='whitespace'):
        vast_instance.run_instances('US', 'test', 'test', configuration)

    wait_for_pending_instances.assert_not_called()


def test_build_docker_login_args_quotes_shell_metacharacters():
    """Preserve registry credentials containing shell metacharacters."""
    login_config = vast_instance.docker_utils.DockerLoginConfig(
        username='robot$project+pull',
        password='token$with&metacharacters',
        server='registry.example.com',
    )

    login_args = vast_instance._build_docker_login_args(login_config)

    assert login_args == (
        '-u \'robot$project+pull\' -p \'token$with&metacharacters\' '
        'registry.example.com')


def test_run_instances_passes_generated_registry_login_to_vast(monkeypatch):
    configuration = _provision_config()
    configuration.node_config['ImageId'] = 'team/image:latest'
    configuration.provider_config['docker_login_config'] = {
        'username': 'registry-user',
        'password': 'registry-password',
        'server': 'registry.example.com',
    }
    monkeypatch.setattr(vast_instance, '_wait_for_no_pending_instances',
                        lambda *_args, **_kwargs: {})
    launch = mock.Mock(return_value='instance-1')
    monkeypatch.setattr(vast_utils, 'launch', launch)
    monkeypatch.setattr(
        vast_instance, '_wait_for_instances_ready', lambda *_args, **_kwargs:
        {'instance-1': _instance('instance-1', 'RUNNING', ssh_port=22)})

    vast_instance.run_instances('US', 'test', 'test', configuration)

    launch_kwargs = launch.call_args.kwargs
    assert launch_kwargs[
        'image_name'] == 'registry.example.com/team/image:latest'
    assert launch_kwargs['login'] == (
        '-u registry-user -p registry-password registry.example.com')
    assert launch_kwargs['private_docker_registry'] is True


def test_run_instances_redacts_registry_password_from_launch_failure(
        monkeypatch, caplog):
    configuration = _provision_config()
    configuration.provider_config['docker_login_config'] = {
        'username': 'registry-user',
        'password': 'registry-password',
        'server': 'registry.example.com',
    }
    monkeypatch.setattr(vast_instance, '_wait_for_no_pending_instances',
                        lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        vast_utils, 'launch',
        mock.Mock(side_effect=RuntimeError(
            'Vast rejected -u registry-user -p registry-password '
            'registry.example.com')))

    with caplog.at_level(logging.WARNING), pytest.raises(
            exceptions.VastProvisioningError) as exc_info:
        vast_instance.run_instances('US', 'test', 'test', configuration)

    formatted_exception = ''.join(
        traceback.format_exception(exc_info.type, exc_info.value, exc_info.tb))
    assert 'registry-password' not in str(exc_info.value)
    assert 'registry-password' not in formatted_exception
    assert 'registry-password' not in caplog.text
    assert '<redacted>' in str(exc_info.value)


def test_run_instances_preserves_registry_override_value_error(
        monkeypatch, caplog):
    configuration = _provision_config()
    configuration.provider_config.update({
        'create_instance_kwargs': {
            'login': 'stale-direct-login',
        },
        'docker_login_config': {
            'username': 'registry-user',
            'password': 'registry-password',
            'server': 'registry.example.com',
        },
    })
    monkeypatch.setattr(vast_instance, '_wait_for_no_pending_instances',
                        lambda *_args, **_kwargs: {})
    sdk = _mock_vast_sdk(monkeypatch)

    with caplog.at_level(logging.WARNING), pytest.raises(
            ValueError, match='SKYPILOT_DOCKER'):
        vast_instance.run_instances('US', 'test', 'test', configuration)

    assert 'stale-direct-login' not in caplog.text
    assert 'registry-password' not in caplog.text
    sdk.search_offers.assert_not_called()


def test_wait_for_instances_ready_treats_null_as_pending(monkeypatch):
    instances = [
        {
            'instance-1': _instance('instance-1', 'NULL')
        },
        {
            'instance-1': _instance('instance-1', 'RUNNING', ssh_port=22)
        },
    ]
    monkeypatch.setattr(vast_instance, '_filter_instances',
                        lambda *_args, **_kwargs: instances.pop(0))
    monkeypatch.setattr(vast_instance.time, 'monotonic', lambda: 0)
    monkeypatch.setattr(vast_instance.time, 'sleep', lambda _seconds: None)

    ready_instances = vast_instance._wait_for_instances_ready(
        'test',
        expected_count=1,
        deadline=30,
        created_instance_ids=['instance-1'])

    assert ready_instances['instance-1']['ssh_port'] == 22


def test_wait_for_instances_ready_treats_resumed_stopped_as_pending(
        monkeypatch):
    instances = [
        {
            'instance-1': _instance('instance-1', 'STOPPED')
        },
        {
            'instance-1': _instance('instance-1', 'RUNNING', ssh_port=22)
        },
    ]
    monkeypatch.setattr(vast_instance, '_filter_instances',
                        lambda *_args, **_kwargs: instances.pop(0))
    monkeypatch.setattr(vast_instance.time, 'monotonic', lambda: 0)
    monkeypatch.setattr(vast_instance.time, 'sleep', lambda _seconds: None)

    ready_instances = vast_instance._wait_for_instances_ready(
        'test',
        expected_count=1,
        deadline=30,
        created_instance_ids=[],
        resumed_instance_ids=['instance-1'])

    assert ready_instances['instance-1']['ssh_port'] == 22


def test_run_instances_returns_resumed_instance_ids(monkeypatch):
    configuration = _provision_config()
    configuration.resume_stopped_nodes = True
    stopped_instance = _instance('instance-1', 'STOPPED')
    monkeypatch.setattr(
        vast_instance, '_wait_for_no_pending_instances',
        lambda *_args, **_kwargs: {'instance-1': stopped_instance})
    start = mock.Mock()
    monkeypatch.setattr(vast_utils, 'start', start)
    monkeypatch.setattr(
        vast_instance, '_wait_for_instances_ready', lambda *_args, **_kwargs:
        {'instance-1': _instance('instance-1', 'RUNNING', ssh_port=22)})
    monkeypatch.setattr(
        vast_utils, 'list_instances',
        lambda: {'instance-1': _instance('instance-1', 'RUNNING', ssh_port=22)})

    record = vast_instance.run_instances('US', 'test', 'test', configuration)

    start.assert_called_once_with('instance-1')
    assert record.resumed_instance_ids == ['instance-1']
    assert not record.created_instance_ids


def test_run_instances_rejects_mismatched_adopted_gpu(monkeypatch):
    """Reject an existing cluster node whose GPU differs from the request."""
    configuration = _provision_config()
    mismatched_instance = _instance(
        'instance-1',
        'RUNNING',
        ssh_port=22,
        gpu_name='H100',
    )
    monkeypatch.setattr(
        vast_instance, '_wait_for_no_pending_instances',
        lambda *_args, **_kwargs: {'instance-1': mismatched_instance})
    start = mock.Mock()
    monkeypatch.setattr(vast_utils, 'start', start)
    launch = mock.Mock()
    monkeypatch.setattr(vast_utils, 'launch', launch)

    with pytest.raises(exceptions.VastProvisioningError, match='H100'):
        vast_instance.run_instances('US', 'test', 'test', configuration)

    start.assert_not_called()
    launch.assert_not_called()


@pytest.mark.parametrize('status',
                         ['EXITED', 'STOPPED', 'FROZEN', 'UNKNOWN', 'OFFLINE'])
def test_wait_for_instances_ready_fails_for_terminal_or_lost_host(
        monkeypatch, status):
    monkeypatch.setattr(
        vast_instance, '_filter_instances', lambda *_args, **_kwargs: {
            'instance-1': _instance(
                'instance-1', status, status_msg='Vast reported failure')
        })

    with pytest.raises(exceptions.VastProvisioningError,
                       match=f'instance-1.*{status}'):
        vast_instance._wait_for_instances_ready(
            'test',
            expected_count=1,
            deadline=30,
            created_instance_ids=['instance-1'])


def test_wait_for_instances_ready_times_out_without_ssh(monkeypatch):
    monkeypatch.setattr(
        vast_instance, '_filter_instances', lambda *_args, **_kwargs:
        {'instance-1': _instance('instance-1', 'RUNNING')})
    monotonic = mock.Mock(side_effect=[0, 30])
    monkeypatch.setattr(vast_instance.time, 'monotonic', monotonic)
    monkeypatch.setattr(vast_instance.time, 'sleep', lambda _seconds: None)

    with pytest.raises(exceptions.VastProvisioningError, match='timed out'):
        vast_instance._wait_for_instances_ready(
            'test',
            expected_count=1,
            deadline=30,
            created_instance_ids=['instance-1'])


def test_vast_readiness_waits_for_a_complete_ssh_endpoint(monkeypatch):
    """Wait through a transient API failure and a missing gateway hostname."""
    almost_ready = _instance('first', 'RUNNING', ssh_port=22)
    almost_ready['ssh_host'] = None
    almost_ready['public_ipaddr'] = '192.0.2.1'
    ready = _instance('first', 'RUNNING', ssh_port=1234)
    ready['ports'] = {'22/tcp': [{'HostPort': '4321'}]}
    get_instances = mock.Mock(side_effect=[
        requests.Timeout('status request timed out'),
        {
            'first': almost_ready
        },
        {
            'first': ready
        },
    ])
    sleep = mock.Mock()
    monkeypatch.setattr(vast_instance, '_filter_instances', get_instances)
    monkeypatch.setattr(vast_instance, 'time',
                        mock.Mock(monotonic=lambda: 0, sleep=sleep))

    assert vast_instance._wait_for_instances_ready('test', 1, 30,
                                                   ['first']) == {
                                                       'first': ready
                                                   }
    assert sleep.call_args_list == [mock.call(10), mock.call(10)]
    assert vast_instance._ssh_endpoint(ready) == ('ssh1.vast.ai', 1234)
    ready['ssh_host'] = None
    ready['public_ipaddr'] = '192.0.2.1'
    assert vast_instance._ssh_endpoint(ready) == ('192.0.2.1', 4321)


def test_vast_loading_rental_uses_full_timeout(monkeypatch):
    """Keep an image pull running beyond the deadline for stalled rentals."""
    now = 0
    ready = _instance('first', 'RUNNING', ssh_port=22)

    def sleep(seconds):
        nonlocal now
        now += seconds

    def filter_instances(*args):
        del args
        return {'first': ready if now >= 20 else _instance('first', 'LOADING')}

    monkeypatch.setattr(vast_instance, '_filter_instances', filter_instances)
    monkeypatch.setattr(vast_instance, 'time',
                        mock.Mock(monotonic=lambda: now, sleep=sleep))

    assert vast_instance._wait_for_instances_ready('test',
                                                   1,
                                                   30, ['first'],
                                                   startup_deadline=15) == {
                                                       'first': ready
                                                   }
    assert now == 20


def test_run_instances_retries_once_on_a_different_machine(monkeypatch):
    first_failure = exceptions.VastProvisioningError(
        'Vast instance provisioning failed for instance-1 (EXITED).',
        instance_ids=['instance-1'])
    filter_instances = mock.Mock(side_effect=[
        {},
        {},
        {
            'instance-2': _instance(
                'instance-2',
                'RUNNING',
                ssh_port=22,
                machine_id=20,
            )
        },
    ])
    monkeypatch.setattr(vast_instance, '_filter_instances', filter_instances)
    monkeypatch.setattr(vast_instance.time, 'monotonic', lambda: 0)
    monkeypatch.setattr(
        vast_instance, '_wait_for_instances_ready',
        mock.Mock(side_effect=[
            first_failure, {
                'instance-2': _instance(
                    'instance-2', 'RUNNING', ssh_port=22, machine_id=20)
            }
        ]))
    monkeypatch.setattr(vast_instance, '_log_instance_diagnostics',
                        lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vast_utils, 'launch',
                        mock.Mock(side_effect=['instance-1', 'instance-2']))
    monkeypatch.setattr(
        vast_utils, 'list_instances',
        mock.Mock(side_effect=[{
            'instance-1': _instance('instance-1', 'EXITED', machine_id=10)
        }, {
            'instance-2': _instance(
                'instance-2', 'RUNNING', ssh_port=22, machine_id=20)
        }]))
    remove = mock.Mock()
    monkeypatch.setattr(vast_utils, 'remove', remove)

    record = vast_instance.run_instances('any', 'test', 'test',
                                         _provision_config())

    assert remove.call_args_list == [mock.call('instance-1')]
    assert vast_utils.launch.call_args_list[1].kwargs[
        'excluded_machine_ids'] == [10]
    assert record.head_instance_id == 'instance-2'
    assert record.created_instance_ids == ['instance-2']


@pytest.mark.parametrize('cleanup_succeeds', [False, True])
def test_stalled_rental_reserves_time_for_safe_replacement(
        monkeypatch, cleanup_succeeds):
    """Replace a stalled rental within the budget only after cleanup."""
    now = 0
    active = {}
    launch_calls = []
    removed = []

    def sleep(seconds):
        nonlocal now
        now += seconds

    def launch(**kwargs):
        launch_calls.append((now, kwargs['excluded_machine_ids'][:]))
        if len(launch_calls) == 1:
            active['first'] = _instance('first',
                                        'NULL',
                                        machine_id=10,
                                        status_msg='Starting with secret')
            return 'first'
        # A recently deleted rental can still appear in the provider list.
        active['first'] = _instance('first', 'EXITED', machine_id=10)
        active['second'] = _instance('second',
                                     'RUNNING',
                                     ssh_port=22,
                                     machine_id=20)
        return 'second'

    def remove(instance_id):
        if not cleanup_succeeds:
            raise RuntimeError('destroy request failed')
        removed.append(instance_id)
        del active[instance_id]

    monkeypatch.setattr(vast_instance, 'time',
                        mock.Mock(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(vast_utils, 'get_api_key', lambda: 'secret')
    monkeypatch.setattr(vast_utils, 'launch', launch)
    monkeypatch.setattr(vast_utils, 'list_instances', lambda: dict(active))
    monkeypatch.setattr(vast_utils, 'remove', remove)

    if cleanup_succeeds:
        record = vast_instance.run_instances('US', 'test', 'test',
                                             _provision_config())
        assert record.head_instance_id == 'second'
        assert launch_calls == [(0, []), (15, [10])]
        assert removed == ['first']
    else:
        with pytest.raises(exceptions.VastProvisioningError,
                           match='NULL.*<redacted>') as error:
            vast_instance.run_instances('US', 'test', 'test',
                                        _provision_config())
        assert 'secret' not in str(error.value)
        assert launch_calls == [(0, [])]


def test_run_instances_selects_head_from_requested_cluster(monkeypatch):
    """Return the requested cluster head when another cluster is present."""
    configuration = _provision_config()
    owned_instance = _instance(
        'owned-head',
        'RUNNING',
        ssh_port=22,
        name='test-head',
    )
    foreign_instance = _instance(
        'foreign-head',
        'RUNNING',
        ssh_port=22,
        name='other-cluster-head',
    )
    monkeypatch.setattr(
        vast_instance, '_wait_for_no_pending_instances',
        lambda *_args, **_kwargs: {'owned-head': owned_instance})
    monkeypatch.setattr(
        vast_instance, '_wait_for_instances_ready',
        lambda *_args, **_kwargs: {'owned-head': owned_instance})
    monkeypatch.setattr(
        vast_utils, 'list_instances', lambda: {
            'foreign-head': foreign_instance,
            'owned-head': owned_instance,
        })

    record = vast_instance.run_instances('US', 'test', 'test', configuration)

    assert record.head_instance_id == 'owned-head'


def test_diagnostics_redact_known_secrets(monkeypatch, caplog):

    def get_logs(instance_id, daemon_logs, tail):
        del instance_id, daemon_logs, tail
        return 'api-key registry-password env-secret'

    monkeypatch.setattr(vast_utils, 'get_instance_logs', get_logs)
    vast_instance.logger.addHandler(caplog.handler)
    try:
        caplog.set_level(logging.DEBUG, logger=vast_instance.logger.name)
        vast_instance._log_instance_diagnostics(
            ['instance-1'], ['api-key', 'registry-password', 'env-secret'])
    finally:
        vast_instance.logger.removeHandler(caplog.handler)

    assert 'api-key' not in caplog.text
    assert 'registry-password' not in caplog.text
    assert 'env-secret' not in caplog.text
    assert '<redacted>' in caplog.text


def test_diagnostics_redact_log_fetch_exception(monkeypatch, caplog):

    def get_logs(instance_id, daemon_logs, tail):
        del instance_id, daemon_logs, tail
        raise RuntimeError('log request exposed registry-password')

    monkeypatch.setattr(vast_utils, 'get_instance_logs', get_logs)
    vast_instance.logger.addHandler(caplog.handler)
    try:
        caplog.set_level(logging.DEBUG, logger=vast_instance.logger.name)
        vast_instance._log_instance_diagnostics(['instance-1'],
                                                ['registry-password'])
    finally:
        vast_instance.logger.removeHandler(caplog.handler)

    assert 'registry-password' not in caplog.text
    assert '<redacted>' in caplog.text


def test_query_instances_maps_all_vast_lifecycle_states(monkeypatch):
    monkeypatch.setattr(
        vast_instance, '_filter_instances', lambda *_args, **_kwargs: {
            'null': _instance('null', 'NULL', status_msg='provisioning'),
            'unknown': _instance(
                'unknown', 'UNKNOWN', status_msg='no heartbeat'),
            'offline': _instance('offline', 'OFFLINE'),
            'frozen': _instance('frozen', 'FROZEN'),
            'other': _instance('other', 'UNRECOGNIZED'),
        })

    statuses = vast_instance.query_instances('test', 'test', {})

    assert statuses['null'] == (status_lib.ClusterStatus.INIT, 'provisioning')
    assert statuses['unknown'] == (status_lib.ClusterStatus.INIT,
                                   'no heartbeat')
    assert statuses['offline'][0] == status_lib.ClusterStatus.INIT
    assert statuses['frozen'][0] == status_lib.ClusterStatus.STOPPED
    assert statuses['other'][0] == status_lib.ClusterStatus.INIT
