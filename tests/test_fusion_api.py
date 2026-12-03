"""ReliableFusion (canlı akış arayüzü): toplu deney koduyla BİREBİR aynı sonuç + giriş denetimleri."""
import numpy as np
import pytest

from src.delay_handling import run_delayed_fusion
from src.fault_injection import Fault, apply_faults
from src.fusion_api import ReliableFusion, read_measurements_csv
from src.integrity import protection_levels
from src.motion_model import generate_piecewise_trajectory
from src.reliability import ReliabilityParams, run_reliability_fusion
from src.sensor_simulator import SensorConfig, simulate_sensors

SIGMA_A = 2.0
T_OUT = np.arange(0, 25.0001, 0.05)
SENSORS = [
    SensorConfig("A", 10, 1.0, 0.3, 1.0, dropout_prob=0.1),
    SensorConfig("B", 10, 3.0, 0.0, 0.1, dropout_prob=0.1, time_offset=0.05),
    SensorConfig("C", 20, 0.1, 0.0, 0.02, dropout_prob=0.02, time_offset=0.025, kind="velocity"),
]


def packets(seed, faults=()):
    t, pos, vel = generate_piecewise_trajectory([0, 0], 2.0, 0.0,
                                                [(10, 0.0), (5, np.pi / 10), (10, 0.0)], 0.01)
    ms, _ = apply_faults(simulate_sensors(SENSORS, t, pos, seed=seed, vel_truth=vel),
                         list(faults), seed=1000 + seed)
    return ms


def _stack(outs):
    ok = [o for o in outs if o is not None]
    return (np.array([o.position for o in ok]), np.array([o.pl for o in ok]),
            np.array([o.alarm for o in ok]), len(outs) - len(ok))


@pytest.mark.parametrize("faults", [[], [Fault("A", "bias", 6.0, 16.0, vector=(4.0, 0.0))],
                                    [Fault("A", "clock", 8.0, 18.0, clock_offset=-0.3)]])
def test_streaming_f7d_equals_batch(faults):
    ms = packets(400, faults)
    outs = ReliableFusion(profile="F7d").run(ms, T_OUT)
    pos, pl, alarm, n_none = _stack(outs)
    b = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True,
                               params=ReliabilityParams(fuse_velocity=True))
    ok = ~np.isnan(b["x"][:, 0])
    assert n_none == np.sum(~ok)
    subs = [(x[:, :2], P[:, :2, :2]) for x, P in b["subsolutions"].values()]
    PL, AL, _ = protection_levels(b["x"][:, :2], b["P"][:, :2, :2], subs)
    assert np.array_equal(pos, b["x"][ok, :2])
    assert np.array_equal(pl, PL[ok])
    assert np.array_equal(alarm, AL[ok])


def test_streaming_f7c_equals_batch_delay_aware_ss():
    ms = packets(401, [Fault("B", "bias", 6.0, 16.0, vector=(0.0, 8.0))])
    outs = ReliableFusion(profile="F7c").run(ms, T_OUT)
    pos, pl, alarm, _ = _stack(outs)
    b = run_reliability_fusion(ms, SIGMA_A, T_OUT, record_tracks=True)
    ok = ~np.isnan(b["x"][:, 0])
    ids = list(b["tracks"])
    subs = [(b["tracks"][o][0][:, :2], b["tracks"][o][1][:, :2, :2])
            for s in ids for o in ids if o != s]
    PL, AL, _ = protection_levels(b["x"][:, :2], b["P"][:, :2, :2], subs)
    assert np.array_equal(pos, b["x"][ok, :2])
    assert np.array_equal(pl, PL[ok]) and np.array_equal(alarm, AL[ok])


def test_layerless_profile_equals_plain_oosm():
    ms = packets(402)
    outs = ReliableFusion(profile="katmansız").run(ms, T_OUT)
    pos, _, alarm, _ = _stack(outs)
    b = run_delayed_fusion(ms, "oosm", SIGMA_A, T_OUT)
    ok = ~np.isnan(b["x"][:, 0])
    assert np.array_equal(pos, b["x"][ok, :2])
    assert not alarm.any()


def test_output_fields_and_fault_visibility():
    ms = packets(403, [Fault("A", "bias", 6.0, 16.0, vector=(8.0, 0.0))])
    f = ReliableFusion(profile="F7d", alert_limit=10.0)
    outs = f.run(ms, T_OUT)
    mid = [o for o in outs if o is not None and 10.0 <= o.t <= 14.0]
    assert all(o.trust["A"] < 0.5 for o in mid[-10:])          # A şüpheli
    assert all(o.modes["B"] == "normal" for o in mid)
    assert all(o.available == (not o.alarm and o.pl < 10.0) for o in mid)
    assert mid[0].position.shape == (2,) and mid[0].P.shape == (4, 4)


def test_input_validation():
    with pytest.raises(ValueError):
        ReliableFusion(profile="yok")
    with pytest.raises(ValueError):
        ReliableFusion(position_sensors=("A", "B", "D"))
    with pytest.raises(ValueError):
        ReliableFusion(profile="katmansız", t_llr=6.0)
    f = ReliableFusion()
    ms = sorted(packets(404), key=lambda m: m.t_arrival)
    f.receive(ms[5])
    with pytest.raises(ValueError):
        f.receive(ms[0])                                        # varış sırası geriye
    from dataclasses import replace
    with pytest.raises(ValueError):
        f.receive(replace(ms[10], sensor_id="X"))
    assert ReliableFusion(t_llr=6.0).params.t_llr == 6.0        # parametre değiştirme


def test_csv_round_trip(tmp_path):
    ms = packets(405)[:200]
    p = tmp_path / "paketler.csv"
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("sensor_id,t_meas,t_arrival,z1,z2,sigma,kind\n")
        for m in ms:
            vals = [float(v) for v in (m.t_meas, m.t_arrival, m.z[0], m.z[1], np.sqrt(m.R[0, 0]))]
            fh.write(f"{m.sensor_id}," + ",".join(repr(v) for v in vals) + f",{m.kind}\n")
    back = read_measurements_csv(p)
    assert len(back) == len(ms)
    for a, b in zip(ms, back):
        assert (a.sensor_id, a.t_meas, a.t_arrival, a.kind) == (b.sensor_id, b.t_meas, b.t_arrival, b.kind)
        assert np.allclose(a.z, b.z) and np.allclose(a.R, b.R)
