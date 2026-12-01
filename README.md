# Research Reproducibility Archive

This repository curates the computational assets underlying recent publications on aqueous interfaces, biomolecular tautomerism,
and electric-field-driven chemistry. The goal is to make **simulation inputs, trained models, and analysis workflows** permanently
accessible so that other researchers can reproduce and extend the studies with minimal friction. 

---

## Published Works

Each entry links to the original article and the companion GitHub repository where input/output files, scripts, and post-processing
notebooks are maintained.

| No. | Title & Link | GitHub | Year | Journal |
|:---:|:-------------|:--------|:----:|:--------|
| 1 | [Double-layer distribution of hydronium and hydroxide ions in the air-water interface](https://pubs.acs.org/doi/10.1021/acsphyschemau.3c00076) | [🔗 GitHub](https://github.com/Zhang-pchao/DoubleLayerAirWater) | 2024 | *ACS Phys. Chem Au* |
| 2 | [Intramolecular and water mediated tautomerism of solvated glycine](https://pubs.acs.org/doi/10.1021/acs.jcim.4c00273) | [🔗 GitHub](https://github.com/Zhang-pchao/GlycineTautomerism) | 2024 | *J. Chem. Inf. Model.* |
| 3 | [Hydroxide and hydronium ions modulate the dynamic evolution of nitrogen nanobubbles in water](https://pubs.acs.org/doi/10.1021/jacs.4c06641) | [🔗 GitHub](https://github.com/Zhang-pchao/N2BubbleIon) | 2024 | *J. Am. Chem. Soc.* |
| 4 | [Propensity of water self-ions at air(oil)-water interfaces revealed by deep potential molecular dynamics with enhanced sampling](https://pubs.acs.org/doi/full/10.1021/acs.langmuir.4c05004) | [🔗 GitHub](https://github.com/Zhang-pchao/OilWaterInterface) | 2025 | *Langmuir* |
| 5 | [Modulation of electric field and interface on competitive reaction mechanisms](https://doi.org/10.1021/acs.jctc.5c00705) | [🔗 GitHub](https://github.com/Zhang-pchao/research/tree/main/GlycineEfield) | 2025 | *J. Chem. Theory Comput.* |
| 6 | [Thermal response of nanobubble suspensions under freeze–thaw cycles through experiment and molecular dynamics simulations](https://doi.org/10.1021/acsami.5c17584) | [🔗 GitHub](https://github.com/Zhang-pchao/research/tree/main/GMX_Ethanol_N2_H2O_Slab) | 2025 | *ACS Appl. Mater. Interfaces* |
| 7 | [Solvent effect on the electrocatalytic nitrogen reduction reaction: a deep potential molecular dynamics simulation with enhanced sampling for the case of the ruthenium single atom catalyst](https://doi.org/10.1039/D5TA09029F) | [🔗 GitHub](https://github.com/Zhang-pchao/research/tree/main/OPES-DPMD-NRR) | 2026 | *J. Mater. Chem. A* |
| 8 | [Nanobubble nucleation and dissolution near the anatase (101)–water interface](https://doi.org/10.1021/jacs.6c05480) | [🔗 GitHub](https://github.com/Zhang-pchao/research/tree/main/OPES-DPMD-Bubble-TiO2) | 2026 | *J. Am. Chem. Soc.* |
| 9 | [Ion-modulated Ostwald ripening dynamics of nitrogen nanobubble pairs](https://doi.org/10.1021/jacs.6c08865) | [🔗 GitHub](https://github.com/Guo-xiangd/Bibubble_ripening) | 2026 | *J. Am. Chem. Soc.* |

## Reactive Voronoi CVs in PLUMED

For new simulations, the PLUMED development version includes three actions in its standard `colvar` module. Use [VORONOI_COORDINATION](https://www.plumed.org/doc-master/user-doc/html/VORONOI_COORDINATION/) for protonation and defect populations, [VORONOI_DISTANCE](https://www.plumed.org/doc-master/user-doc/html/VORONOI_DISTANCE/) for defect-weighted separation, and [VORONOI_POSITION](https://www.plumed.org/doc-master/user-doc/html/VORONOI_POSITION/) for location relative to a physical reference.

For the published inputs and their migration notes, see [glycine](https://github.com/Zhang-pchao/GlycineTautomerism/blob/main/Voronoi_collective_variables/README.md), [water interfaces](https://github.com/Zhang-pchao/OilWaterInterface/blob/main/Voronoi_CVs/README.md) and [a reactive nitrogen site](OPES-DPMD-NRR/Voronoi_collective_variables/README.md).
