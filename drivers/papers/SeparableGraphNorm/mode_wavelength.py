#!/usr/bin/env python3
"""Transverse wavelength (in cells) of the lowest field-energy mode from a SeparableNormTransport2D --modesFile CSV: the
sign changes of the mode-0 cell means along the mesh row nearest the outflow boundary (largest t).
Usage: mode_wavelength.py FILE.csv   ->  prints "<sign changes> <cells in the row> <wavelength in cells>".  Stdlib only."""
import csv, sys

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r['mode'] == '0']
tmax = max(float(r['t']) for r in rows)
top = sorted((float(r['x']), float(r['mean'])) for r in rows if abs(float(r['t']) - tmax) < 1e-12)
changes = sum(1 for (_, a), (_, b) in zip(top, top[1:]) if a * b < 0)
print(changes, len(top), f"{2 * len(top) / changes:.2f}" if changes else "inf")
