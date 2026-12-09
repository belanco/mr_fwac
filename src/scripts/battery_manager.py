# Use in a systemd unit file.
import subprocess
import sys
import time

from scripts.UPS_Module_3S.INA219 import INA219
from shared.config import Config

config = Config()
ina219 = INA219(addr=0x41)

failures: int = 0

while True:
    try:
        # From INA219 source code
        bus_voltage = ina219.getBusVoltage_V()  # voltage on V- (load side)
        # Sanity check, reject impossible values
        if bus_voltage <= 6.0 or bus_voltage > 15:
            raise ValueError(f"Invalid bus voltage: {bus_voltage}V")

        current = ina219.getCurrent_mA()  # current in mA
    except (OSError, ValueError) as e:
        print(f"Sensor read error: {e}", flush=True)
        time.sleep(5)
        continue

    # Calculate battery percentage. Also from INA219 source code
    p = (bus_voltage - 9) / 3.6 * 100
    p = min(p, 100)
    p = max(p, 0)

    # Increment failures if battery is critical and discharging.
    # Filters out transient voltage sags from sudden CPU spikes
    # if the battery is low for 3 consecutive cycles
    if (
        p <= config.battery.critical_threshold and current < 0
    ):  # Checking the current to prevent shutting down when charging.
        failures += 1
        print(
            f"Low battery warning ({p:.1f}%, {bus_voltage:.2f}V) - strike {failures}/3",
            flush=True,
        )
        if failures >= 3:
            print("Battery is critical, shutting down.")
            subprocess.run(["systemctl", "poweroff"], check=False)
            sys.exit(0)
    else:
        failures = 0

    time.sleep(5)  # Check every 5 seconds to save CPU
