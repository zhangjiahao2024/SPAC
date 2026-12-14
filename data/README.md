# Data

This folder contains a processed subset of the **Arizona Ring Experiments Dataset (ARED)**. It lets you run the SPAC workflow end to end.

## Files

| File | Content |
|---|---|
| `Cars_ARED_subset.parquet` | Processed trajectories of 15 vehicles: 10 stable and 5 oscillatory |
| `../code/fixed_split_subset.json` | Train/validation split and SHA-256 checksum of the subset |

## Operating States

| Operating state | Cases | Trajectories |
|---|---|---|
| Stable | [case names] | 10 |
| Oscillatory | [case names] | 5 |

## Structure

- Each row is one vehicle at one time step.
- A trajectory is identified by (`case`, `id`). `code/prepare_two_stage.py` uses the key `f"{case}_{int(id)}"` and sorts each trajectory by `t`.
- Each row also holds the leader's position and speed (`x_lead`, `v_lead`). Each trajectory can therefore be simulated on its own, without the leader's trajectory.
- The subset keeps complete trajectories. Its columns and types match the full processed dataset.

| Column | Type | Description |
|---|---|---|
| `t` | float64 | Time |
| `id` | int64 | Vehicle (follower) ID |
| `pos` | float64 | Vehicle position |
| `v` | float64 | Vehicle speed |
| `a` | float64 | Vehicle acceleration |
| `dX` | float64 | Spacing to the leader |
| `dV` | float64 | Speed difference to the leader |
| `mass` | float64 | Vehicle mass (VT-CPFM-1) |
| `A_f` | float64 | Frontal area (VT-CPFM-1) |
| `C_d` | float64 | Aerodynamic drag coefficient (VT-CPFM-1) |
| `eta` | float64 | Driveline efficiency (VT-CPFM-1) |
| `idle` | float64 | Idle fuel rate (VT-CPFM-1) |
| `fuel_rate` | float64 | Measured fuel consumption rate |
| `lead_id` | int64 | Leader vehicle ID |
| `case` | string | Experiment case |
| `x_lead` | float64 | Leader position |
| `v_lead` | float64 | Leader speed |
| `id0` | int64 | Original vehicle ID in ARED |

## Usage

```bash
python -u code/prepare_two_stage.py --data data/Cars_ARED_subset.parquet --split code/fixed_split_subset.json --root runs/subset
```

Then run the Step 2 and Step 3 commands in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) with `--root runs/subset --prep runs/subset/work/prep.pkl`.

The subset only checks that the workflow runs. Results obtained from it differ from those reported in the manuscript.

## Full Dataset

The full processed dataset used in the manuscript, with all trajectories, is available from the corresponding author upon reasonable request ([name, email]).

The raw ARED data are publicly available from the [Vanderbilt University Institutional Repository](https://hdl.handle.net/1803/9358).

## Source and Citation

If you use these data, please cite the original ARED sources:

- Wu, F., et al., 2018. The Arizona Ring Experiments Dataset (ARED). Dataset, Vanderbilt University Institutional Repository. https://hdl.handle.net/1803/9358
- Wu, F., et al., 2019. Tracking vehicle trajectories and fuel rates in phantom traffic jams: Methodology and data. *Transportation Research Part C: Emerging Technologies* 99, 82–109. https://doi.org/10.1016/j.trc.2018.12.012
- Stern, R.E., et al., 2018. Dissipation of stop-and-go waves via control of autonomous vehicles: Field experiments. *Transportation Research Part C: Emerging Technologies* 89, 205–221. https://doi.org/10.1016/j.trc.2018.02.005
