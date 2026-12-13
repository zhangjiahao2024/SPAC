
# SPAC: Spectrum-informed Profiled Adaptive Calibration

SPAC is a calibration framework for car-following (CF) and fuel consumption models. It aims to identify competitive compromises between spacing and fuel-rate accuracy under limited online simulation budgets.

## Overview

The framework combines:

- **Fuel-parameter profiling:** Bounded least-squares estimation of fuel-model parameters.
- **Learned parameter prior:** A neural network conditioned on operating-state and spectral descriptors.
- **Preference-decomposed D-CEM:** Multi-objective calibration across predefined preferences.
- **Spectral constraints:** Candidate screening and acceleration-spectrum admissibility checks.

## Supported Models

Car-following models:
- Intelligent Driver Model (IDM)
- Gipps model
- Gazis-Herman-Rothery (GHR) model
- Optimal Velocity Model (OVM)

Fuel consumption model:
- VT-CPFM-1

## Supported Dataset
Arizona Ring Experimental Dataset (ARED)

## Installation

Installation instructions will be provided with the source code.

## Usage

Configuration details and reproducibility instructions follow the [REPRODUCIBILITY](REPRODUCIBILITY.md).

## Citation

The associated manuscript is currently under review at *Transportation Research Part B: Methodological*. Formal citation information will be provided upon publication.

In the meantime, please reference this repository when using the SPAC implementation:

https://github.com/zhangjiahao2024/SPAC

## License

## License

See [LICENSE](LICENSE) for details.
