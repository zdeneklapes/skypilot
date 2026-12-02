"""Tests for the CUDA check run in Vast GB10 containers."""
# pylint: disable=protected-access

from unittest import mock

import pytest

from sky import clouds
from sky import Resources
from sky.provision.vast import gpu_check
from sky.utils import common_utils
from sky.utils import resources_utils
from sky.utils import yaml_utils


def test_gb10_check_is_rendered_after_sky_runtime(monkeypatch, tmp_path):
    """Run the bounded CUDA check as its own setup step after installing Sky."""
    cloud = clouds.Vast()
    resources = mock.Mock(spec=Resources,
                          instance_type='vastv2-1x-GB10-121856-20-124608',
                          resolved_cloud_offer=None,
                          cluster_config_overrides={},
                          max_hourly_cost=None,
                          network_tier=None)
    resources.assert_launchable.return_value = resources
    resources.extract_docker_image.return_value = 'worker:arm64'
    monkeypatch.setattr(cloud, 'get_accelerators_from_instance_type',
                        lambda _: {'GB10': 1})
    variables = cloud.make_deploy_resources_variables(
        resources=resources,
        cluster_name=resources_utils.ClusterName('test', 'test'),
        region=clouds.Region('any'),
        zones=None,
        num_nodes=1,
    )
    variables.update(num_nodes=1,
                     docker_login_config=None,
                     credentials={},
                     ray_skypilot_installation_commands='echo install-wheel;')
    config_path = str(tmp_path / 'vast.yml')
    common_utils.fill_template('vast-ray.yml.j2', variables, config_path)
    bootstrap, gpu_probe = yaml_utils.read_yaml(config_path)['setup_commands']

    assert 'install-wheel' in bootstrap
    assert gpu_probe.startswith('timeout -k 5s 60s ')
    assert gpu_probe.endswith('-m sky.provision.vast.gpu_check 1 121856')


@pytest.mark.parametrize(('arch', 'devices', 'error'), [
    ('aarch64', [('NVIDIA GB10', 121856)], None),
    ('x86_64', [('NVIDIA GB10', 121856)], 'ARM64'),
    ('aarch64', [('NVIDIA GB10', 92160)], '121856 MiB'),
    ('aarch64', [('NVIDIA RTX 5090', 121856)], 'RTX 5090'),
    ('aarch64', [], 'Found:'),
    ('aarch64', [('NVIDIA GB10', 121856)] * 2, 'Found:'),
])
def test_gb10_runtime_device_validation(monkeypatch, arch, devices, error):
    """Keep incorrect architecture, GPU identity, or capacity out of Ray."""
    monkeypatch.setattr(gpu_check.platform, 'machine', lambda: arch)
    monkeypatch.setattr(gpu_check, '_cuda_devices', lambda: devices)
    if error is None:
        gpu_check.validate_gb10(1, 121856)
    else:
        with pytest.raises(RuntimeError, match=error):
            gpu_check.validate_gb10(1, 121856)


def test_gb10_runtime_reads_cuda_devices(monkeypatch):
    """Read the real driver interface without relying on NVML VRAM fields."""
    cuda = mock.Mock()
    cuda.cuInit.return_value = 0
    cuda.cuDeviceGet.return_value = 0

    def set_count(output):
        output._obj.value = 1
        return 0

    def set_name(output, length, device):
        del length, device
        output.value = b'NVIDIA GB10'
        return 0

    def set_size(output, device):
        del device
        output._obj.value = 121856 * 1024 * 1024
        return 0

    cuda.cuDeviceGetCount.side_effect = set_count
    cuda.cuDeviceGetName.side_effect = set_name
    cuda.cuDeviceTotalMem_v2.side_effect = set_size
    monkeypatch.setattr(gpu_check.ctypes, 'CDLL', mock.Mock(return_value=cuda))

    assert gpu_check._cuda_devices() == [('NVIDIA GB10', 121856)]
    gpu_check.ctypes.CDLL.assert_called_once_with('libcuda.so.1')
