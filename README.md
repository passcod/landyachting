# Land yacht performance model

A physical model of two Windthrill land yachts (blokart-style karts; the brand
no longer exists). It works out how they sail now, and how much difference new
sails or other modifications would make. The main aim is having fun in less
wind, and in more wind directions.

- **[Summary](docs/summary.md): every idea compared, start here**
- **[The Sand Tiger](docs/sand-tiger.md): a separate model of a much bigger, wooden yacht**
- [Results](docs/results.md): current performance, modifications, wind directions
- [Polar diagrams](docs/polars.md): speed at every angle to the wind
- [New sail shapes](docs/sails.md): longer foot, fuller top, or a jib
- [Spinnaker](docs/spinnaker.md): a big light sail on a pole, for winds along the beach
- [Wheels](docs/wheels.md): what rolling drag is worth
- [Starting motor](docs/motor.md): push, energy and weight
- [Turning around](docs/turns.md): tacking against gybing
- [Observations](docs/observations.md): what the owners have seen, and how each point is used
- [Measurements](docs/measurements.md): where the dimensions come from
- [Videos](docs/videos.md): measured speeds, and how far the sail twists
- [Raising the boom](docs/raising-the-boom.md): a modification that gains less than first thought
- [`data/windthrill.toml`](data/windthrill.toml): every dimension and part, with its uncertainty

## Using it

Needs Python 3.11 or later.

```sh
pip install -e '.[dev]'
python -m landyacht weight     # weight estimate, part by part
python -m landyacht calibrate  # refit to the observations (about a minute)
python -m landyacht report     # rewrite docs/results.md (about a minute)
python -m landyacht polars     # redraw the polar diagrams
python -m landyacht turns      # simulate turning around
python -m landyacht sails      # compare new sail shapes
python -m landyacht spinnaker  # try a sail on a pole out front
python -m landyacht wheels     # other wheels
python -m landyacht motor      # a motor for starting
python -m landyacht sand-tiger # the bigger yacht (about a minute)
pytest
```

When a real measurement replaces a guess, edit `data/windthrill.toml`, then run
`calibrate` and `report`. To try a modification, add it to `MODS` in
`landyacht/compare.py`.

## How it works

1. The sail is split into eight horizontal strips. Each sees its own wind, since
   wind is weaker near the ground, and its own angle, since the sail twists.
2. For each kart speed, the model picks the boom angle, twist and sail depth that give the
   most drive without lifting a wheel.
3. The kart settles where drive equals rolling drag, air drag and slope.
4. Unknowns such as sand drag are drawn at random from plausible ranges, and
   only combinations that match the observations are kept. Every prediction is
   made with all of them, which is why results are ranges.

## What it doesn't cover

- Strength. It says nothing about whether the mast, struts or wheels can take
  more load.
- Sinking while parked. "Start unaided" is for a fresh stop only.
- Tipping in turns, sideways sliding, gusts, and the gravity load shifting between wheels.
- Exact sail shape. Lift and drag curves are generic ones for a thin sail.
