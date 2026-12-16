"""Rig configuration: how amplifier outputs map to ADC inputs and physical units.

Everything that depends on the wiring of one particular rig lives here and is
saved as JSON (``rig_config.json`` next to the project by default), so the same
code runs on the simulator and on the real set-up.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

ADC_FULL_SCALE_COUNTS = 32768.0
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "rig_config.json"
# The rig's settings as kept with the program (and on GitHub). rig_config.json is this PC's working copy:
# it is rewritten every time the program closes, so it is not under version control itself.
RIG_DEFAULTS_NAME = "rig_defaults.json"
CURRENT_OUTPUT = "Current command"


@dataclass
class ChannelConfig:
    """One recorded signal.

    ``volts_per_unit`` is the amplifier output scaling seen by the ADC, in volts
    per physical unit. Axoclamp-2B "10 Vm" output = 10 mV per mV = 0.010 V/mV.
    """

    name: str
    adc: int
    units: str
    volts_per_unit: float
    role: str = "aux"  # "vm", "im" or "aux"
    offset: float = 0.0  # subtracted after scaling, in physical units
    enabled: bool = True

    def units_per_count(self, adc_range_v: float) -> float:
        return adc_range_v / ADC_FULL_SCALE_COUNTS / self.volts_per_unit


def is_current_command(kind: str, units: str) -> bool:
    return kind == "analog" and str(units).strip().lower() == "na"


@dataclass
class OutputConfig:
    """One DAC output: a TTL trigger for a stimulator, or an analogue command."""

    name: str
    dac: int
    kind: str = "ttl"  # "ttl" or "analog"
    units: str = "V"
    units_per_volt: float = 1.0  # analogue only: physical units per DAC volt
    ttl_high_v: float = 5.0
    enabled: bool = True

    @property
    def is_current_command(self) -> bool:
        """An analogue output scaled in nA drives the amplifier's current command, not a stimulator."""
        return is_current_command(self.kind, self.units)

    def volts(self, amplitude: float) -> float:
        """DAC voltage for a pulse of the given amplitude."""
        if self.kind == "ttl":
            return self.ttl_high_v
        return amplitude / self.units_per_volt


@dataclass
class AnalysisConfig:
    standard_rmp_mv: float = -75.0  # amplitudes are normalised to this potential
    reversal_mv: float = 0.0  # endplate current reversal potential
    nls_factor: float = 0.8  # McLachlan & Martin (1981) "f"
    mepp_rise_ms: float = 0.5  # template time constants
    mepp_decay_ms: float = 3.0
    mepp_threshold: float = 4.0  # template-match detection criterion
    mepp_min_amp_mv: float = 0.2
    mepp_max_amp_mv: float = 5.0
    lowpass_hz: float = 2000.0  # zero-phase filter used for measurements
    epp_blank_ms: float = 0.6  # ignored after each stimulus (artefact)
    epp_search_ms: float = 12.0  # peak search window after the stimulus
    epp_baseline_ms: float = 2.0  # baseline window before each stimulus
    r_min_step_na: float = 0.05  # resistance: smallest current step used
    r_settle_ms: float = 10.0  # resistance: wait after a step before measuring (membrane charging)
    r_average_ms: float = 5.0  # resistance: averaging window before and after the step


@dataclass
class CEDConfig:
    dll_path: str = ""  # full path to the 64-bit Use1401 library; empty = search
    command_dir: str = ""  # folder with ADCMEM/MEMDAC command files; empty = default
    unit: int = 0  # 0 = first 1401 found
    clock: str = "H"  # H = 4 MHz crystal source, present in every 1401
    ext_trigger_rising: bool = False  # CED default is a falling TTL edge


@dataclass
class RigConfig:
    device: str = "sim"  # "sim" or "ced1401"
    sample_rate_hz: float = 20000.0  # per channel
    adc_range_v: float = 5.0
    dac_range_v: float = 5.0
    dac_latency_s: float = 0.0  # measured DAC-to-ADC delay (loop-back test)
    data_dir: str = str(Path.home() / "Documents" / "NMJ_Data")
    save_abf: bool = True  # write an Axon ABF copy (all channels in one file) next to every recording
    channels: list[ChannelConfig] = field(default_factory=list)
    outputs: list[OutputConfig] = field(default_factory=list)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    ced: CEDConfig = field(default_factory=CEDConfig)

    # ---- convenience -------------------------------------------------
    def active_channels(self) -> list[ChannelConfig]:
        return [c for c in self.channels if c.enabled]

    def channel_by_role(self, role: str) -> ChannelConfig | None:
        for c in self.active_channels():
            if c.role == role:
                return c
        return None

    def output_by_name(self, name: str) -> OutputConfig | None:
        for o in self.outputs:
            if o.name == name and o.enabled:
                return o
        return None

    def nerve_output(self) -> OutputConfig | None:
        """The enabled output that triggers the nerve stimulator (a TTL output if there is one)."""
        outs = [o for o in self.outputs if o.enabled and not o.is_current_command]
        return next((o for o in outs if o.kind == "ttl"), outs[0] if outs else None)

    def current_output(self) -> OutputConfig | None:
        """The enabled analogue output wired to the amplifier's current command (units nA)."""
        return next((o for o in self.outputs if o.enabled and o.is_current_command), None)

    def validate(self) -> list[str]:
        problems = []
        chans = self.active_channels()
        if not chans:
            problems.append("No input channel is enabled.")
        adcs = [c.adc for c in chans]
        if len(set(adcs)) != len(adcs):
            problems.append("Two enabled channels use the same ADC input.")
        if not any(c.role == "vm" for c in chans):
            problems.append("No channel has the role 'vm' (membrane potential).")
        for c in chans:
            if c.volts_per_unit <= 0:
                problems.append(f"Channel '{c.name}' needs a positive V/unit scaling.")
        dacs = [o.dac for o in self.outputs if o.enabled]
        if len(set(dacs)) != len(dacs):
            problems.append("Two enabled outputs use the same DAC.")
        if self.sample_rate_hz <= 0:
            problems.append("Sample rate must be positive.")
        return problems

    # ---- persistence -------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RigConfig":
        return _build(cls, d)

    def save(self, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def save_as_rig_defaults(self, folder: Path | str = PROJECT_DIR) -> Path:
        """Write these settings as the ones that travel with the program (``rig_defaults.json``).

        The data folder is left out: it belongs to the PC and the user, and a
        fresh copy uses Documents/NMJ_Data of whoever runs it.
        """
        d = self.to_dict()
        d.pop("data_dir", None)
        out = Path(folder) / RIG_DEFAULTS_NAME
        out.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> "RigConfig":
        p = Path(path)
        if not p.exists():
            # a fresh copy of the program: start from the rig's settings that come with it, if any
            p = p.with_name(RIG_DEFAULTS_NAME)
            if not p.exists():
                return default_rig()
        rig = cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        if not any(o.kind == "analog" for o in rig.outputs):
            # settings saved before the resistance test pulse existed: offer its output, switched off
            taken = {o.dac for o in rig.outputs}
            rig.outputs.append(current_command_output(next(d for d in range(1, 9) if d not in taken)))
        return rig


_LIST_TYPES = {"channels": ChannelConfig, "outputs": OutputConfig}
_NESTED_TYPES = {"analysis": AnalysisConfig, "ced": CEDConfig}


def _build(cls, d: dict):
    """Build a dataclass from a dict, ignoring unknown keys (old/new config files)."""
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        if f.name in _LIST_TYPES and isinstance(v, list):
            v = [_build(_LIST_TYPES[f.name], x) for x in v]
        elif f.name in _NESTED_TYPES and isinstance(v, dict):
            v = _build(_NESTED_TYPES[f.name], v)
        kwargs[f.name] = v
    obj = cls(**kwargs)
    assert is_dataclass(obj)
    return obj


def current_command_output(dac: int = 1) -> OutputConfig:
    """Analogue output for the amplifier's external current command, switched off until it is wired.

    Axoclamp-2B, bridge mode: EXT. ME1 COMMAND takes 10 x H nA per volt = 1 nA/V with the x0.1 headstage.
    """
    return OutputConfig(CURRENT_OUTPUT, dac=dac, kind="analog", units="nA", units_per_volt=1.0, enabled=False)


def default_rig() -> RigConfig:
    """Defaults for an Axoclamp-2B with an HS-2 x0.1L headstage on a CED 1401.

    * 10 Vm output            -> 10 mV per mV      = 0.010 V/mV
    * Im output (10/H mV/nA)  -> 100 mV per nA     = 0.100 V/nA   (H = 0.1)
    * DAC 0                   -> TTL trigger for the isolated nerve stimulator
    * DAC 1                   -> current command, 1 nA/V (off until enabled in the rig settings)
    """
    return RigConfig(
        channels=[
            ChannelConfig("Vm", adc=0, units="mV", volts_per_unit=0.010, role="vm"),
            ChannelConfig("Im", adc=1, units="nA", volts_per_unit=0.100, role="im"),
        ],
        outputs=[OutputConfig("Nerve stim", dac=0, kind="ttl"), current_command_output(1)],
    )
