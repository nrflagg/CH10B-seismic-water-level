# CH10B-seismic-water-level

Figures and analysis for

Randolph-Flagg, N., Hurwitz, S., Mittal, T., Clor, L., Howle, J., Peek, S. E., & Manga, M. Water-level changes in a well in Long Valley Caldera, eastern California, induced by teleseismic waves. Submitted to Journal of Geophysical Research: Solid Earth.

The water level in well CH-10B drops by centimeters to about a meter within minutes of the arrival of seismic waves from distant earthquakes and recovers over tens of minutes. The paper compares the drops with ground motion for earthquakes of magnitude 7 or larger between 2008 and 2024 and proposes a model in which the permeability of a fracture zone follows the strain of the waves.

## Contents

`CH10B_figures.ipynb` is the notebook (`CH10B_figures.py` is the same code as a script). Part 1 is the model of Section 5.5, Equations 1 to 7, and Figures 9 and 10. Part 2 reads `data/` and draws Figures S1 to S15 of the Supporting Information. Part 3 draws Figures 1, 4, 5, 6, 7 and 11 of the main text. The notebook does not collect data and does not search for model parameters; it reads the saved searches. It runs in about two minutes.

`data/` holds what the notebook reads.

| file | contents |
|---|---|
| `events.csv` | one row per earthquake: source parameters, peak ground velocity, water-level drop, the verdict of the check by hand |
| `records/` | for each earthquake with a model run: vertical ground velocity (0.01 to 0.1 Hz, every second) and the water-level change |
| `waves/` | three-component velocity for the two earthquakes of Figure S11 |
| `tide_series.csv.gz`, `tide_strain.csv.gz` | water level and barometer every 15 minutes; theoretical tidal volume strain |
| `catalog_li2021.csv.gz` | the earthquake catalog of Li et al. (2021) for Long Valley Caldera |
| `shelly2016.csv.gz` | relocated earthquakes of the 2014 swarms, Shelly et al. (2016) (Figure 4) |
| `fits/` | saved parameter searches and the tables derived from them |
| `series/` | water-level and velocity windows for the figures of the main text |
| `temperature_clips.csv.gz` | temperature at 140 ft and 160 ft around the arrivals (Figure S15) |
| `constants.json` | settings of the analysis |

`figures/` holds the figures as the notebook draws them.

`listen/index.html` is a page for listening to the earthquakes and the model, to build intuition for how the model works. Open the file in a browser; it is also at https://nrflagg.github.io/ch10b-listen-k7q2/.

## Running

Open `CH10B_figures.ipynb` in Jupyter from a copy of this repository, or in Google Colab (the notebook then downloads `data/` from this repository). It needs numpy, scipy, pandas and matplotlib; scikit-learn only if the random forest is rerun, astropy only if the tidal strain is recomputed, cartopy for the coastlines of Figure 1 and obspy for the focal mechanisms of Figures 5 and 6.

## Data sources

Water level: U.S. Geological Survey, National Water Information System, site 373930118491602, and Clor et al. (2018) for the five-second record. Seismograms: Northern California Seismic Network (NC) and Southern California Seismic Network (CI), from the Northern California Earthquake Data Center. Earthquake parameters: ANSS Comprehensive Earthquake Catalog. Local earthquakes: Li, B. Q., Smith, J. D., & Ross, Z. E. (2021), Science Advances, 7(35), eabi8368, and Shelly, D. R., Ellsworth, W. L., & Hill, D. P. (2016), Journal of Geophysical Research: Solid Earth, 121, 1776–1795.

Figure S12 reads model runs saved by the working notebook (`fits/waves_test.csv`); they were made with a parameter set close to, but not identical with, Table 2.

## License

The code is under the MIT License (`LICENSE`). The data and figures are under CC BY 4.0. The catalog of Li et al. (2021) is redistributed under its own CC BY 4.0 license.
