# Observations

No beach tests are needed: the model is calibrated on what the owners already know.

## Used to calibrate

| Observation | Accepted range in the model |
|---|---|
| With no wind, a push to 5–7 km/h carries kart and pilot 20–30 m, heading 45–60° off straight down the beach | 15–40 m |
| About 30 km/h in 15 knots | 25–36 km/h |
| In 15 knots, the pilot can sit in the kart and start from there | 12.5–17 knots |
| Empty, it takes off from a stop at 8–9 knots | 7–10.5 knots |
| Empty, it probably keeps rolling at about 5 knots | 3–7 knots |
| Video: 44 km/h with the wind well behind the beam, 17–19 knots gusting 25 | 16–26 knots |

The ranges are wide on purpose. The wind figures are estimates, and the wind
varies across the beach: it can be 10 knots by the water and 7 near the dunes.

A second video, 19 km/h on 8 March 2025, was used until the owner corrected the wind:
the archive said 8–10 knots, but it was 15 or more. Refitting without it kept exactly
the same samples, so no result changed.

All winds are taken as 10 m winds, like a forecast. Treating the owners' figures
as wind at 2 m on the beach was tried first, and hardly anything could then match
both those figures and the videos.

## Not used, so they check the model

| Observation | Model |
|---|---|
| With a pilot, it starts being fun at 11–12 knots | reaches 15 km/h at about 11.5 knots (10–13) |
| 20 July 2024: 24–34 km/h, from two photos 2 s apart, in 21 knots gusting 30. Speed was being held back, and gusts could tip a kart | somewhat faster at full power |
| On a day forecast at 8 knots, nearly at a standstill, with 10–15 minutes of sailing all day | about 4 km/h (1–6) after a push in 8 knots |
| At speed, a wheel often lifts | full power can lift a wheel from about 13 knots (11–15) |
| Photo: windward wheel about 20 cm off the sand, the kart leaning about 8° and under control | not modelled: the simulated pilot eases before a wheel lifts |
| Pilots set a full sail in light wind and a flat one in strong wind | the same, see below |
| In light wind, sailing back up the beach is impossible | going up needs several knots more than going down |

## Background

- When a kart stops, it settles: a little at once, 1 cm or more within a minute,
  and up to about 3 cm. Leaving that takes far more force than rolling, so the
  skill is to keep moving.
- Ideal sailing is long legs of 1 km or more along the beach, there and back.
  One-way runs between Glinks Gully and Baylys Beach (17 km) are fun too.
- They currently go in SSW to SW winds.
- Tyres are run slightly soft. The wheel centres are sun-damaged and are the
  next part due for replacement.

## Sail depth

The pilots change the sail's curve. Pulled flat for strong wind, it is still about
5 cm deep near the boom. In light wind they let it fill to 15–20 cm. The battens
hold the upper sail flatter. In the model this is 4–16% of the chord at the foot,
falling to 40% of that higher up, and the simulated pilot picks the best depth.

The upper-sail figure is a guess, and so is how much maximum lift grows with depth;
the second is one of the calibrated unknowns.

## Sand across the beach

- Top of the beach: loose, dry sand with the most drag.
- Middle: the firmest, but it varies with how wet it is. The model is calibrated on this.
- Bottom: surface water adds a lot of drag, and deeper water stops the kart.

In strong wind, driving up into the loose sand is the safe way to slow down.
At speed, a foot on the ground isn't an option. A kart that can sail through
softer sand is therefore also harder to stop, which matters for bigger sails.

## Turning

None of this was used for calibration. Results are in [turns.md](turns.md).

| What the pilots see | Model |
|---|---|
| Light-wind turns are about 5 m across and take about 2 s | about 2–3 s |
| Fast turns are 10–15 m across, with the wheels sliding | steering as hard as in light wind, but from about 33 km/h, slides out to 8–13 m |
| In light wind, gybing keeps speed better | yes; wide tacks at 10 knots sometimes stop |
| In stronger wind, tacking slows the kart, which makes it safer | only slightly: 0–2 km/h slower than after a gybe, since sliding does most of the slowing |
| Strong-wind turns take less than 1 s | not for a whole half turn, which would need over 3 g. It fits the nose swinging round, which happens faster than the path turns when sliding |

Karts can tip in a turn taken too fast. As a rough sum, a turn at 0.45 g, such as
15 km/h around a 4 m radius, uses about a third of the kart's resistance to
tipping. When the turn throws the kart the same way as the sail is pushing it,
a wheel can lift in about 20% less wind than when going straight.

Sliding is a safety valve. At 0.4–0.6 g of grip, turning alone uses about 30–45%
of the resistance to tipping, so the tyres let go first. Tipping needs something more:
the sail still pulling, a gust, or the wheels digging in and stopping the slide.
