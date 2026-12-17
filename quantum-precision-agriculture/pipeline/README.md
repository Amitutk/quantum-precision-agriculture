# Data pipeline: ADD YOUR SCRIPTS HERE

Put the scripts that build the field dataset here:
- the Google Earth Engine script for Sentinel-2 L2A extraction (cloud masking with the SCL layer, the 8 indices,
  60% clear-area threshold, daily interpolation with gaps over 20 days left empty);
- the NASA POWER download script (T2M, RH2M, PS, maximum and minimum temperature, precipitation);
- the probe-data cleaning script (removal of empty records, overflow codes, temperature-channel repair,
  mg/kg to kg/ha conversion);
- the label script (FAO-56 Hargreaves irrigation need and soil-test fertilizer need).

Remove any API keys or Earth Engine service-account files before committing.
