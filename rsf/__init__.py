"""
rsf — Reliable Sensor Fusion

Delay-aware, timing-aware Kalman fusion of delayed and possibly faulty sensors with online
integrity monitoring (solution-separation protection levels).

    from rsf import ReliableFusion, read_measurements_csv
    fusion = ReliableFusion(profile="F7d", alert_limit=10.0)
    for out in fusion.run(read_measurements_csv("packets.csv"), output_times):
        print(out.position, out.pl, out.alarm, out.trust)
"""
from rsf.fusion_api import PROFILES, FusionOutput, ReliableFusion, read_measurements_csv
from rsf.sensor_simulator import Measurement

__version__ = "1.0.0"
__all__ = ["ReliableFusion", "FusionOutput", "PROFILES", "read_measurements_csv", "Measurement",
           "__version__"]
