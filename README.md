# battery-dispatch

Profit-maximising dispatch of a 2 MW / 4 MWh battery trading in two electricity markets
(Market 1 half-hourly, Market 2 hourly), 2018–2020. Technical exercise for the Aurora Energy
Research Modelling Software Engineer role.

## Summary

The battery is dispatched with a mixed-integer linear programme (SciPy / HiGHS), one day at a
time: each day is optimised with the next 24 hours of prices in view, and the energy left at
midnight is carried into the next day. The model covers both markets (Market 2 commitments last a
full hour), the 5% loss on charge and on discharge, one 2 MW connection shared by the two markets,
and a binary variable that stops the battery charging and discharging at once; an independent
validator re-checks every plan before any result is written. Revenue, cycles, lifetime and
payback are then worked out from the plan. The headline finding is that pure profit-maximising
dispatch wears the battery out in 4.3 years, before it pays back its capex, while an optional wear
cost in the objective stretches its life to 10 years and makes it pay. The main simplifications
are perfect foresight within each 48-hour window, a price-taker battery, and degradation that is
reported but not fed back into the dispatch.

## Setup

Python 3.12 or newer, on macOS, Linux or Windows (from [python.org](https://www.python.org) if
the system one is older).

```bash
git clone https://github.com/Hefesto23/battery-dispatch-milp.git
cd battery-dispatch-milp
python3 -m venv .venv              # Windows: py -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

On Windows, `.venv\Scripts\activate` works in PowerShell and cmd. Commands are run from the
repository folder, where the two Aurora workbooks are in `data/`. For the exact package versions
used for the results, install with `pip install -r requirements-lock.txt` and then
`pip install -e . --no-deps`.

## Run

```bash
battery-dispatch                                       # 2018-2020, writes to results/ (~2½ min)
battery-dispatch -s 2019-01-01 -e 2019-12-31 -o scratch/2019   # one year, another folder
battery-dispatch --wear-cost 11 -o scratch/wear11      # with a wear cost
battery-dispatch --help                                # all options
```

| Option | Default | Meaning |
|---|---|---|
| `--params`, `--prices` | the workbooks in `data/` | input files |
| `-s/--start`, `-e/--end` | all the data | period, `YYYY-MM-DD`, both days included |
| `--lookahead-hours` | 24 | hours of prices seen beyond each day |
| `--wear-cost` | 0 | £ per MWh taken out of the storage |
| `-o/--output` | `results/` | folder for the result files |

## Results

`results/` holds the default run: `dispatch.csv` (the plan, one row per half-hour), `yearly.csv`
(one row per year) and `summary.json` (the headline numbers).

| Year | Revenue | Fixed cost | Net profit | Cycles |
|---|---|---|---|---|
| 2018 | £68,061 | £5,000 | £63,061 | 976 |
| 2019 | £65,018 | £5,000 | £60,018 | 1,181 |
| 2020 | £77,802 | £5,000 | £72,802 | 1,333 |

- **Per year**: £70.3k of revenue, £65.3k after the fixed cost, 1,163 cycles.
- **Lifetime**: the 5,000-cycle limit comes before the 10-year life, so the battery lasts 4.3
  years and does not pay back its £500k capex (payback 7.7 years, lifetime net value –£219k,
  undiscounted).
- **Markets**: Market 1 revenue is negative every year: the battery buys in Market 1 and sells in
  Market 2, which pays £3.5/MWh more on average and £8.5/MWh more from 15:00 to 21:00.
- **Sensitivity**: 12 hours of lookahead already give the full revenue, and a wear cost of
  £11/MWh gives the best lifetime net value (10 years, +£46k).

## Documentation

Each module in `src/battery_dispatch/` starts with a docstring explaining its part, and the
tests in `tests/` show the expected behaviour.

## How it fits together

```mermaid
flowchart LR
    X[(data/ workbooks)] --> D[data.py<br/>align the markets]
    X --> P[params.py<br/>battery and costs]
    D --> R[rolling.py<br/>day + 24 h window]
    P --> M[model.py<br/>MILP, HiGHS]
    R <--> M
    R --> V[validate.py<br/>independent check]
    V --> E[economics.py<br/>revenue, cycles, payback]
    P --> E
    E --> O[(results/)]
```

`cli.py` runs this pipeline. Only `params.py` and `data.py` read Excel; the model works on plain
arrays.

## Tests

```bash
pytest          # about 20 seconds
ruff check .
```
