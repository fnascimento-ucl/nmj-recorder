"""Acquisition hardware back-ends."""
from __future__ import annotations

from ..config import RigConfig
from .base import AcquisitionDevice, DeviceError, DeviceInfo

__all__ = ["AcquisitionDevice", "DeviceError", "DeviceInfo", "create_device"]


def create_device(rig: RigConfig) -> AcquisitionDevice:
    """Build (but do not open) the device selected in the rig configuration."""
    if rig.device == "sim":
        from .simulated import SimulatedDevice

        dev = SimulatedDevice()
        dev.apply_rig(rig)
        return dev
    if rig.device == "ced1401":
        from .ced1401 import CED1401Device

        return CED1401Device(rig.ced)
    raise DeviceError(f"Unknown device type '{rig.device}'")
