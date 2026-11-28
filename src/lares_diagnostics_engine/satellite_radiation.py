"""The satellite reference: what the sun put on each roof plane.

The tilted irradiance of every plane of the site, derived from satellite
images (EUMETSAT SARAH-3 through Open-Meteo), is stored hourly in
`satellite_radiation` — one row per hour, plane and model, in W/m². It is
measured, not forecast, which is what makes it a reference a plane's day
can be judged against in hindsight.

This module names the identity of those rows once, so the reader on the
fault side cannot drift from the writer.
"""

from __future__ import annotations

# The one model the series is stored under.
MODEL = "eumetsat_sarah3"
