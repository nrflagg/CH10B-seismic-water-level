# CH10B-seismic-water-level

Code to draw the figures of

Randolph-Flagg, N., Hurwitz, S., Mittal, T., Clor, L., Howle, J., Peek, S. E., & Manga, M. Water-level changes in a well in Long Valley Caldera, eastern California, induced by teleseismic waves. Submitted to Journal of Geophysical Research: Solid Earth.

The water level in well CH-10B drops by centimeters to about a meter within minutes of the arrival of seismic waves from distant earthquakes, and recovers over tens of minutes. The paper proposes that the permeability of a fracture zone near the well follows the strain of the waves, so that each cycle pumps water away from the well.

## What is here

- `CH10B_figures.ipynb`: the notebook. It draws Figures 1, 4, 5, 6, 7, 9, 10 and 11 in the order of the paper, with short notes and the equations. `CH10B_figures.py` is the same code as a script.
- `data/`: the files the notebook reads.
- `figures/`: the figures as the notebook draws them.
- `listen/index.html`: a page for listening to the earthquakes and the model. Open it in a browser, or at https://nrflagg.github.io/ch10b-listen-k7q2/.

| file | contents |
|---|---|
| `data/events.csv` | one row per earthquake: source parameters, peak ground velocity, water-level drop, and whether the drop was checked by hand |
| `data/records/` | for each modeled earthquake: vertical ground velocity (0.01 to 0.1 Hz, every second) and water-level change |
| `data/series/`, `data/series.csv` | the water-level and velocity windows of Figures 4 to 6 |
| `data/shelly2016.csv.gz` | relocated earthquakes of the 2014 swarms (Shelly et al., 2016), for Figure 4 |
| `data/fits/` | the saved parameter search for the Ridgecrest record, the model runs listed in Section 5.6, Table 1, and focal mechanisms |
| `data/constants.json` | settings of the analysis |

## Running

Open the notebook in Jupyter from a copy of this repository, or in Google Colab:
https://colab.research.google.com/github/nrflagg/CH10B-seismic-water-level/blob/main/CH10B_figures.ipynb
In Colab it downloads `data/` from this repository. It needs numpy, scipy, pandas and matplotlib; cartopy draws the coastlines of Figure 1 and obspy the focal mechanisms of Figures 5 and 6. The first run installs cartopy and obspy if they are missing.

## Data sources

Water level: U.S. Geological Survey, National Water Information System, site 373930118491602, and Clor et al. (2018) for the five-second record. Seismograms: Northern California Seismic Network (NC) and Southern California Seismic Network (CI), through the Northern California Earthquake Data Center. Earthquake parameters: ANSS Comprehensive Earthquake Catalog. Local earthquakes: Shelly, D. R., Ellsworth, W. L., & Hill, D. P. (2016), Journal of Geophysical Research: Solid Earth, 121, 1776–1795.

## License

The code is under the MIT License (`LICENSE`). The data and figures are under CC BY 4.0.
