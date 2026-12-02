"""Verify a Vast GB10 container's CUDA device before starting the runtime."""
import ctypes
import platform
import sys
from typing import List, Tuple


def _check_cuda(result: int, operation: str) -> None:
    if result:
        raise RuntimeError(f'{operation} failed with CUDA error {result}.')


def _cuda_devices() -> List[Tuple[str, int]]:
    """Return each CUDA device's name and total memory in MiB."""
    cuda = ctypes.CDLL('libcuda.so.1')
    _check_cuda(cuda.cuInit(0), 'cuInit')
    count = ctypes.c_int()
    _check_cuda(cuda.cuDeviceGetCount(ctypes.byref(count)), 'cuDeviceGetCount')

    devices = []
    for ordinal in range(count.value):
        device = ctypes.c_int()
        name = ctypes.create_string_buffer(256)
        size = ctypes.c_size_t()
        _check_cuda(cuda.cuDeviceGet(ctypes.byref(device), ordinal),
                    'cuDeviceGet')
        _check_cuda(cuda.cuDeviceGetName(name, len(name), device),
                    'cuDeviceGetName')
        _check_cuda(cuda.cuDeviceTotalMem_v2(ctypes.byref(size), device),
                    'cuDeviceTotalMem')
        devices.append((name.value.decode(), size.value // (1024 * 1024)))
    return devices


def validate_gb10(expected_count: int, minimum_memory_mib: int) -> None:
    """Require the ARM64 image to see the requested GB10 CUDA devices."""
    if platform.machine().lower() not in ('aarch64', 'arm64'):
        raise RuntimeError('Vast GB10 requires a Linux ARM64 runtime image.')

    devices = _cuda_devices()
    if len(devices) != expected_count or any(name.strip().casefold() not in (
            'gb10', 'nvidia gb10') or memory_mib < minimum_memory_mib
                                             for name, memory_mib in devices):
        raise RuntimeError(
            f'Expected {expected_count} GB10 CUDA device(s) '
            f'with at least {minimum_memory_mib} MiB per device. '
            f'Found: {devices!r}.')


if __name__ == '__main__':
    try:
        validate_gb10(int(sys.argv[1]), int(sys.argv[2]))
    except (OSError, RuntimeError) as exc:
        sys.exit(f'Vast GB10 GPU verification failed: {exc}')
