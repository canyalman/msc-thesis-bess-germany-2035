# Large-Scale Battery Expansion in Germany's Energy Transition: Assessing System Impacts Towards 2035

Analysis code for a master's thesis at TU Berlin. The notebooks read solved PyPSA-DE networks
and produce every figure, table and number reported in the thesis.

The model code is in the PyPSA-DE fork [canyalman/pypsa-de](https://github.com/canyalman/pypsa-de).
The solved networks are not included in this repository because of their size.

## Notebooks

Run the notebooks in numerical order. Notebooks 01–04 and 11–15 read the cache written by 00.
Notebook 07 reads the cache of 06, notebooks 08 and 09 read the cache of 07, and notebook 10 reads
the caches of 07 and 08. Notebooks 11 and 15 also read the caches of 07, 08 and 10, and notebook 13
reads a table written by 01.

| Notebook | Content | Thesis section |
| --- | --- | --- |
| `00_extract_and_validate` | Extracts the 2013 runs to `data/` and checks them | – |
| `01_reference_system` | 2035 reference system with optimised Li-ion capacity | 3.6 |
| `02_bess_pathways` | Prescribed Li-ion BESS scenarios (15, 35 and 55 GW) | 4 |
| `03_long_duration_storage` | Iron-air and adiabatic CAES cases, iron-air at fixed Li-ion levels | 5.1–5.2.2 |
| `04_appendix` | Supplementary tables | Appendix |
| `05_weather_years` | Characterisation of the weather years 1996, 2010, 2013 and 2023 | 3.4.4 |
| `06_weather_year_results` | Weather years with non-German investment re-optimised | Supporting check, not shown |
| `07_weather_controlled` | Weather years with optimised Li-ion capacity | 4.3.2 |
| `08_weather_bess` | Prescribed Li-ion scenarios in each weather year | 4.3.2 |
| `09_weather_dispatch` | 2013 reference capacities operated with other weather years | 6.3, Appendix |
| `10_weather_iron_air` | Iron-air cases in each weather year | 5.2.3 |
| `11_price_peaks` | Highest prices, curtailment by 20 GW step and price periods in each weather year | 4.2.1, 4.3, 5.2.3 |
| `12_storage_siting` | Location of iron-air and adiabatic CAES | 5.1.1, 5.1.2 |
| `13_reference_pathway` | Reference capacities in 2025, 2030 and 2035, Li-ion level in 2030 | 3.4.1, Appendix |
| `14_technology_assumptions` | Cost and technical assumptions for new capacity in 2035 | 3.3.1 |
| `15_result_mechanisms` | Calculations behind the explanations of the results | 4, 5 |

Shared functions, colours and metric definitions are in `thesis_common.py`. The merit-order
helpers are in `thesis_merit_order.py`.

## Model runs

All runs use PyPSA-DE with myopic foresight, 27 clustered nodes and a three-hour resolution.
The 2013 weather year is used unless stated otherwise. The table gives the branch and commit
of [canyalman/pypsa-de](https://github.com/canyalman/pypsa-de) for each run folder. Each commit
was identified by comparing the configuration stored in the solved 2035 network with the
configuration files of the branch.

| Run folder | Content | Branch | Commit |
| --- | --- | --- | --- |
| `endo_4h_3h_2025base_fixedgas_2026-09-14` | Reference pathway 2025–2035, Li-ion optimised, CO₂ cap | `base-run-4h-3h-2025-fixed-gas` | `573ba7cb` |
| `bess_fixed_nonde_co2_price_2026-09-23` | Li-ion BESS 15, 35 and 55 GW | `bess-fixed-nonde-co2-price` | `4d4e375f` |
| `iron_air_fixed_nonde_3h_2026-09-25` | Iron-air with optimised and with fixed Li-ion capacity | `iron-air-fixed-nonde-3h-2025base` | `c9fd58f5` |
| `caes_rte69_fixed_nonde_3h_2026-09-25` | Adiabatic CAES with optimised Li-ion capacity | `caes-fixed-nonde-3h-2025base-rte69` | `45ddc44b` |
| `thesis_weather_controlled_<year>_2026-10-23` | Weather years, Li-ion optimised | `thesis-weather-controlled-<year>` | 1996: `191844fd`, 2010: `21887010`, 2023: `290b5209` |
| `thesis_weather_bess_<year>_2026-10-25` | Weather years, Li-ion BESS 15, 35 and 55 GW | `thesis-weather-bess-<year>` | 1996: `600d940a`, 2010: `ee5e50c6`, 2023: `09ccbccb` |
| `thesis_weather_iron_air_<year>_2026-11-03` | Weather years, iron-air cases | `thesis-weather-iron-air-<year>` | 1996: `1492adac`, 2010: `0b900a31`, 2023: `3113a4a2` |
| `thesis_weather_dispatch_<year>_2026-10-24` | Weather years, 2013 reference capacities without investment | `thesis-weather-dispatch-<year>` | 1996: `12641c2a`, 2010: `644c332c`, 2023: `e5baf2b3` |
| `thesis_weather_<year>_2026-10-1x` | Weather years, non-German investment re-optimised (notebook 06) | `thesis-weather-<year>` | 1996: `bf93f4df`, 2010: `c23c1769`, 2023: `0c4e74d1` |

The 2013 counterparts of the weather-year runs are the first four runs in the table.

## Running the notebooks

1. Solve the runs listed above with the PyPSA-DE workflow, or obtain the solved networks. Keep
   them in `<pypsa-de>/cluster-results/<run folder>/<scenario>/networks/`.
2. Set the environment variable `THESIS_RESULTS_DIR` to `<pypsa-de>/cluster-results`.
   Notebook 01 also reads `resources/regions_onshore_base_s_27.geojson` from the PyPSA-DE
   folder, and notebook 14 reads `data/pypsa-de/custom_costs_nep_2023.csv`. For notebook 14,
   save [`costs_2035.csv`](https://raw.githubusercontent.com/PyPSA/technology-data/v0.14.0-2020-v2/outputs/costs_2035.csv)
   of the PyPSA technology-data release `v0.14.0-2020-v2` as
   `data/technology_data_v0.14.0-2020-v2_costs_2035.csv` in this repository.
3. Use the conda environment of the PyPSA-DE repository (`envs/environment.yaml`). The results
   were produced with Python 3.11, PyPSA 1.1.2, pandas 3.0.1, matplotlib 3.10.8, xarray 2026.2.0
   and geopandas 1.1.3.
4. Run the notebooks from 00 to 15. Figures are written to `figures/` (PDF and PNG), tables to
   `tables/` (LaTeX and CSV) and intermediate data to `data/`.

## Data

`data/weather/ninja_de_1980_2019.csv.gz` contains German national capacity factors for wind and
solar for 1980–2019 from Renewables.ninja (Pfenninger and Staffell, 2016; Staffell and
Pfenninger, 2016), licensed under CC BY-NC 4.0. It is used only for the long-term comparison in
notebook 05.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The
Renewables.ninja data file in `data/weather/` keeps its own CC BY-NC 4.0 license.
