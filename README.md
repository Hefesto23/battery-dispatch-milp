# battery-dispatch

Profit-maximising dispatch of a 2 MW / 4 MWh battery trading in two electricity markets
(Market 1 half-hourly, Market 2 hourly), 2018–2020. Technical exercise for the Aurora Energy
Research Modelling Software Engineer role.

## Summary

The battery is dispatched with a mixed-integer linear programme (SciPy / HiGHS) in a rolling
horizon: each day is optimised together with the next 24 hours of prices, only the first day is
kept, and the state of charge is carried into the next window. The model covers both markets
(Market 2 commitments last a full hour), the 5% loss on charge and on discharge, the 2 MW
connection limit shared by the two markets, and a binary variable that forbids charging and
discharging at the same time; an independent validator re-checks every plan. Over 2018–2020 the
battery earns £210.9k (£70.3k a year, £65.3k after the fixed cost), mostly by buying in Market 1
and selling in Market 2, and cycles 1,163 times a year, so the 5,000-cycle limit is reached after
4.3 years; against a £500k capex the investment does not pay back within that life (payback 7.7
years, undiscounted lifetime net value –£219k). The main simplifications are perfect foresight
inside each 48-hour window, no value for the energy left in the battery at the end of a window, a
price-taker battery, and degradation that is reported but not fed back into the dispatch. An
optional wear cost (`--wear-cost`) makes the optimiser skip trades that are not worth the cycles
they use: at about £11 per MWh the battery cycles 486 times a year, lasts the full 10 years and
the lifetime net value turns positive (+£46k), at the cost of 15% of the revenue.

## Setup

Python 3.12 or newer (the results were produced with Python 3.13).

```bash
git clone <repository-url>
cd battery-dispatch
python -m venv .venv
source .venv/bin/activate          # Windows (Git Bash): source .venv/Scripts/activate
pip install -e ".[dev]"
```

The two Aurora workbooks are in `data/` (`attachment_1.xlsx`: battery and cost parameters,
`attachment_2.xlsx`: prices). To install the exact versions used for the results, run
`pip install -r requirements-lock.txt` and then `pip install -e . --no-deps` instead.

## Run

```bash
battery-dispatch                   # all three years, writes to results/
python -m battery_dispatch --help  # the options below
```

It optimises one small problem per day (1,096 in total); the full run takes about 2½ minutes on a
laptop (less with a wear cost, more with a longer lookahead).

| Option | Default | Meaning |
|---|---|---|
| `--params` | `data/attachment_1.xlsx` | battery and cost parameters |
| `--prices` | `data/attachment_2.xlsx` | the two price sheets |
| `--start`, `--end` | first and last day | period to optimise, `YYYY-MM-DD`, both inclusive |
| `--lookahead-hours` | 24 | future prices the optimiser sees beyond each day |
| `--wear-cost` | 0 | £ per MWh taken out of the storage, charged in the optimisation |
| `--output` | `results/` | folder for the result files |

Examples:

```bash
battery-dispatch --start 2019-01-01 --end 2019-12-31 --output scratch/2019
battery-dispatch --wear-cost 25 --output scratch/wear25
```

## Results

The committed files in `results/` come from the default run.

| File | Contents |
|---|---|
| `dispatch.csv` | one row per half-hour: both prices, charge and discharge in each market, total charge and discharge, stored energy |
| `yearly.csv` | revenue by market, fixed cost, net profit and cycles for each calendar year |
| `summary.json` | the headline numbers below, plus the validation figures |

| Year | Revenue | Fixed cost | Net profit | Cycles |
|---|---|---|---|---|
| 2018 | £68,061 | £5,000 | £63,061 | 976 |
| 2019 | £65,018 | £5,000 | £60,018 | 1,181 |
| 2020 | £77,802 | £5,000 | £72,802 | 1,333 |

- Revenue £70.3k a year, net profit £65.3k a year after the £5k fixed cost, 1,163 cycles a year.
- The 5,000-cycle limit comes before the 10-year life, so the battery lasts 4.3 years; the
  payback of the £500k capex is 7.7 years, so the investment does not pay for itself in that
  time (lifetime net value –£219k, undiscounted).
- Market 1 revenue is negative in every year: the battery buys in Market 1 and sells in
  Market 2, which pays £3.5/MWh more on average and £8.5/MWh more from 15:00 to 21:00.
- Cycle definition: one cycle is a full nominal capacity (4 MWh) taken out of the storage; the
  discharge loss counts, partial cycles add up.

- Sensitivity: 12 hours of lookahead already give all the revenue that 24 or 48 hours give,
  and a wear cost of about £11/MWh gives the highest lifetime net value (+£46k instead of
  –£219k).

## Documentation

Every module in `src/battery_dispatch/` opens with a docstring that explains its part in plain
words (the formulation in `model.py`, the cleaning of the clock-change days in `data.py`, the
rules re-checked in `validate.py`), and the tests in `tests/` read as examples of the expected
behaviour. `python -m battery_dispatch --help` lists every option.

On GitHub the Markdown files, tables and the diagram below render directly. Locally, any
Markdown viewer works (in VS Code: open the file and press `Ctrl+Shift+V`).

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
arrays and knows nothing about files.

## Tests

```bash
pytest          # all tests, about 20 seconds
ruff check .    # lint
```

The tests cover the optimiser on hand-computed cases, the energy balance across window
boundaries, the validator (including a plan that deliberately breaks the rules), the economics,
the workbook readers and the command line.
