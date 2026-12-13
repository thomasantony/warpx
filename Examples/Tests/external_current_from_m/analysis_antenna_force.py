#!/usr/bin/env python3

import sys
from pathlib import Path

rows = [
    [float(value) for value in line.split()]
    for line in Path(sys.argv[1]).read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]
assert len(rows) == 2 and all(len(row) == 8 for row in rows), (
    f"unexpected force diagnostic shape: {rows}"
)
assert all(value == value and abs(value) != float("inf") for row in rows for value in row), (
    "force diagnostic contains non-finite values"
)
times = [row[1] for row in rows]
assert abs(times[0] - 0.5e-9) < 1.0e-18 and abs(times[1] - 1.5e-9) < 1.0e-18, (
    f"force rows are not timestamped at the source half steps: {times}"
)

# Integral of J_ext cross a uniform B is zero for a closed source current.
force = [row[2:5] for row in rows]
assert max(abs(value) for row in force for value in row) < 1.0e-8, (
    f"nonzero uniform-field net force: {force}"
)

# The y-directed magnetic moment reverses over these two source phases. With
# uniform Bz its torque is +x for positive My and -x for negative My.
torque_x = [row[5] for row in rows]
assert torque_x[0] > 0.0 and torque_x[1] < 0.0, f"unexpected torque phase: {torque_x}"

print(f"AntennaForce uniform-field force and torque phase check passed: {rows}")
