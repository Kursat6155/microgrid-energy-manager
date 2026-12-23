# 00 — Microgrid basics

**Level:** Beginner. No prior knowledge of power systems or optimisation is
assumed.

## 1. What is a microgrid?

A microgrid is a small electricity network with its own supply and a
connection to the larger grid. In this project it has four pieces:

1. **PV plant** — solar panels that produce power when the sun shines.
2. **Battery** — stores energy and releases it later.
3. **Gas generator** — a controllable generator that can be switched on and off.
4. **Grid connection** — lets the site import power when it is short and
   export surplus power when it has too much.

At each hour a controller decides how much power the battery should charge or
discharge and whether the generator should run. The simulator then checks the
energy balance and computes the hourly cost.

## 2. Power (kW) and energy (kWh)

Power is a rate; energy is an amount. If something uses 100 kW of power for
3 hours, it uses:

```
energy = power × time = 100 kW × 3 h = 300 kWh
```

All prices in this project are per kWh. If the import price is 0.15 EUR/kWh,
importing 300 kWh costs `300 × 0.15 = 45 EUR`.

The battery is rated in kWh (how much energy it holds) and in kW (how fast it
can charge or discharge). The battery in this project holds 2000 kWh and can
charge or discharge at up to 500 kW.

## 3. A three-hour example by hand

Use the illustrative parameters from `mgems.config.MicrogridConfig`: no
battery action, no generator, grid import/export limit 800 kW, export price
0.08 EUR/kWh. The three hours are:

| Hour | Load (kW) | PV (kW) | Import price (EUR/kWh) |
|---:|---:|---:|---:|
| 1 | 400 | 0 | 0.15 (F3) |
| 2 | 500 | 400 | 0.28 (F1) |
| 3 | 300 | 600 | 0.28 (F1) |

Hour 1: PV is zero, so the site imports the whole 400 kWh load at 0.15 EUR/kWh:

```
cost_1 = 400 × 0.15 = 60 EUR
```

Hour 2: PV produces 400 kW and load is 500 kW. The remaining deficit is
`500 − 400 = 100 kW`, imported at 0.28 EUR/kWh:

```
cost_2 = 100 × 0.28 = 28 EUR
```

Hour 3: PV produces 600 kW and load is 300 kW. The surplus is
`600 − 300 = 300 kW` and is exported at 0.08 EUR/kWh, which gives revenue:

```
cost_3 = −300 × 0.08 = −24 EUR
```

Total for the three hours:

```
60 + 28 − 24 = 64 EUR
```

The simulator uses exactly this accounting, plus battery wear, generator fuel,
no-load and start-up costs, unserved-energy penalties and the end-of-period
terminal settlement.

## 4. Why a controller can beat a simple rule

The battery lets the site move energy in time: charge when power is cheap or
surplus, discharge when power is expensive or needed. The generator adds a
second option, with a minimum stable output of 160 kW and a start-up cost of
20 EUR every time it goes from off to on. The rolling model-predictive
controllers build a 24 h forecast from past data and solve a mixed-integer
linear programme each hour. The rules use simple thresholds. The
reinforcement-learning agent learns a policy from simulated 2017 hours.

## 5. Exercises

1. A load draws 100 kW for 3 h. How much energy does it use?
2. PV produces 400 kW and load is 250 kW for 1 h, with no battery and no
   generator. How much is exported and what export revenue does it earn?
3. The battery starts at 1000 kWh. It charges at 500 kW AC for 1 h (one-way
   efficiency 0.95) and then discharges at 475 kW AC for 1 h. What are the
   final SoC and the total wear cost at 0.02 EUR/kWh of AC throughput?

### Short answers

1. `100 × 3 = 300 kWh`.
2. Surplus `400 − 250 = 150 kW` for 1 h is 150 kWh exported; revenue
   `150 × 0.08 = 12 EUR`.
3. Charging adds `0.95 × 500 = 475 kWh`, so SoC becomes 1475 kWh;
   discharging removes `475 / 0.95 = 500 kWh`, so the final SoC is 975 kWh.
   Throughput is `500 + 475 = 975 kWh`, so wear is `0.02 × 975 = 19.50 EUR`.
