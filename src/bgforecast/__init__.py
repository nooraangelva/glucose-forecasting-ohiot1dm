"""
bgforecast - blood glucose forecasting and glycaemic risk prediction on OhioT1DM.

Modules
- config  : paths, horizons, thresholds
- data    : loading, cleaning, windowing, labels, scaling
- models  : linear baseline and deep backbones (GRU, TCN, Transformer)
- train   : training / inference loops
- metrics : forecasting and risk metrics
- plots   : shared figures
"""
