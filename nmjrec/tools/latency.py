"""Measure the delay between a DAC command and what the ADC sees.

Connect the DAC output to a spare ADC input with a BNC cable (a T-piece on the
stimulator trigger is fine). A step is played and recorded with the normal
synchronised start. The ADC input is listed several times per frame, so it is
sampled several times per DAC update and the delay is resolved to a fraction of
a sample. The result goes into the rig settings as ``dac_latency_s``; every
stimulus time in every file is corrected by it.

The delay may depend on the sample rate (a DAC that updates one clock tick
late has a delay of one sample period), so measure at the rate you record at.
"""
from __future__ import annotations

import time

import numpy as np

from ..hardware.base import AcquisitionDevice, DeviceError


def measure_dac_latency(device: AcquisitionDevice, dac: int, adc: int, rate_hz: float = 20000.0,
                        step_v: float = 4.0, repeats: int = 5) -> float:
    """Latency in seconds (median of ``repeats`` sweeps), to 1/8 sample or better where the rate allows."""
    over = int(max(1, min(8, device.info.max_aggregate_rate_hz // rate_hz)))
    fs = device.actual_rate(rate_hz, over)
    n = int(round(0.05 * fs))
    n += n % 2
    onset = n // 4
    wave = np.zeros((n, 1), dtype=np.float32)
    wave[onset:n // 2, 0] = step_v
    results = []
    try:
        for _ in range(repeats):
            device.arm_sweep([adc] * over, fs, n, [dac], wave)
            device.trigger_sweep()
            deadline = time.perf_counter() + n / fs + 5.0
            while not device.sweep_ready():
                if time.perf_counter() > deadline:
                    raise DeviceError("Latency test: the sweep did not complete.")
                time.sleep(0.002)
            # row-major flattening puts the repeated input back in time order, `over` samples per DAC update
            volts = device.read_sweep().astype(float).ravel() * device.info.adc_range_v / 32768.0
            base = volts[:(onset - 2) * over].mean()
            top = volts[(onset + n // 8) * over:(n // 2 - 2) * over].mean()
            if top - base < 0.5 * step_v:
                raise DeviceError(f"Latency test: no step seen on ADC {adc} ({top - base:.2f} V of {step_v:g} V). "
                                  f"Is DAC {dac} connected to ADC {adc}?")
            start = (onset - 2) * over
            j = start + int(np.flatnonzero(volts[start:] >= base + 0.5 * (top - base))[0])
            # the edge fell between fine samples j-1 and j: take the middle
            results.append((j - 0.5) / (over * fs) - onset / fs)
    finally:
        device.stop()
    return float(np.median(results))
