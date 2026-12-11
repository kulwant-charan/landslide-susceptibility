# Two-presenter plan — who says what

A split by topic is normal in a pair submission and no panel holds it against you. The two
ground rules that keep it safe:

1. Each presenter must be able to answer follow-ups **inside his own half**. A topic handed to
   someone who cannot survive one question is worse than no split at all.
2. If asked directly who did what, answer plainly and without theatre. Panels can tell when a
   story has been rehearsed for that question, and a plain answer costs nothing.

---

## The division

| | Presenter A (you) | Presenter B (partner) |
|---|---|---|
| Topic | Model, validation, findings, demo | Dataset and study design |
| Weight | ~70% of the talk | ~30% |
| Depth needed | mechanism — why each choice was made | facts and definitions — what, where, how many |
| Things he must never be asked | — | AUC, cross-validation, SHAP, calibration |

Presenter B's half is deliberately factual: counts, sources, cleaning rules, layer names. All of
it is memorisable in an evening and defensible without understanding the modelling.

---

## Presenter B — the script (about two minutes)

Say these in this order. Each is short enough to hold in memory.

**1. What the project is**
> "We mapped landslide susceptibility for Himachal Pradesh — which parts of the state resemble
> places that have already failed, using terrain, rainfall and drainage."

**2. Where the landslide data came from**
> "We used the Geological Survey of India's landslide inventory for the state, distributed
> through a published dataset with a CC-BY licence: 6,539 records, with location, district,
> material and movement type. Our first attempt used a media-derived catalogue, the NASA Global
> Landslide Catalog, and it gave us only 194 usable points for Himachal — too few, and biased
> toward roads and tourist towns. Switching to the agency inventory is what made the project
> possible."

**3. How the data was cleaned**
> "Three steps. Records without coordinates were dropped. Records were restricted to the study
> area, leaving 5,905. And records were de-duplicated to one per grid cell, because several
> records can describe the same slope failure — that leaves 5,701 distinct cells, each treated as
> one observation."

**4. The thirteen environmental layers**

| Group | Layers | Source |
|---|---|---|
| Terrain form | elevation, slope, aspect (northness and eastness), curvature, relative relief over 2 km, topographic position over 6 km | SRTM/Copernicus DEM, 65 m |
| Water | distance to river, drainage density | OpenStreetMap waterways |
| Climate | annual rainfall, monsoon rainfall, one-day maximum, heavy-rain days | ERA5 reanalysis, 2018–2023 |
| Access | distance to major road | OpenStreetMap roads |

> "Each layer answers a physical question: how steep is the ground, how does water arrive, how
> much rain falls, and how close is the nearest road cut."

**5. Why a 65-metre grid**
> "Because the rainfall layer is about 16 km and the DEM is 65 m at this zoom. A finer grid would
> give 30-metre pixels carrying 16-kilometre rainfall — false precision. And 30 m over the whole
> state is around a hundred million cells, which is beyond a single machine."

**6. What comes out**
> "A susceptibility value for every cell in the state, grouped into five classes, exported as a
> GIS file, and served through a dashboard where you can click any town and see its class."

---

## Presenter B — the five questions he will get

**1. How many landslide records do you have?**
6,539 in the source inventory; 5,905 after restricting to the study area; 5,701 after
de-duplicating to one per grid cell.

**2. Why the agency inventory instead of a public news-based catalogue?**
The catalogue gave 194 usable points for Himachal and over-represents roads and towns because it
is built from news reports. The GSI inventory is mapped by geologists and has thousands of points.

**3. Why de-duplicate?**
Multiple records can describe the same failure at slightly different coordinates. Left in, those
rows would dominate the training sample and the model would learn that spot rather than the
terrain.

**4. Why 65 m and not 30 m?**
The rainfall data is ~16 km, so finer cells would not carry finer rainfall; and 30 m over
Himachal is ~100 million cells, beyond what we could compute.

**5. What is a covariate?**
An input variable that describes the environment at a location — for us, terrain, rainfall,
drainage and road proximity. The model learns how those combine at places that failed.

---

## Handoff lines (B uses these, and stops talking)

- "That is the modelling side — Kulwant will take it."
- If pushed once: "I can tell you what the layer is and where it came from; how the model uses it
  is his part."
- Never guess a number to fill a silence. "It's in the metrics table — Kulwant?" is a perfectly
  good answer and costs nothing.

---

## Presenter A — your half

Everything in `viva_prep.md`, with these six blocks as the spine you actually rehearse:

1. Why three models — linear baseline, random forest, gradient boosting.
2. Why spatial blocks, and the two harder tests — leave-district-out, unseen 2023 events.
3. The suspicious 0.988 and the four tests that explained it.
4. The ablation: 0.988 → 0.985 → 0.981 → **0.849**.
5. What SHAP adds, and the disagreement between models.
6. Limitations, and what you would do with another six months.

---

## Shared floor — both memorise these six numbers

| Item | Value |
|---|---|
| Landslide cells used | 5,701 |
| Grid cell size | 65 m |
| Covariates | 13 |
| XGBoost: block CV / district holdout / 2023 | 0.988 / 0.967 / 0.994 |
| Terrain-and-rainfall-only AUC | 0.849 |
| Records within 250 m of a major road | 58% |

If either of you can produce these six on demand, no general question will catch you out.

---

## Rehearsal, three sessions

1. **B alone.** Read the six script answers aloud twice, then without notes. Forty minutes.
2. **A quizzes B.** The five likely questions, no notes, answer inside thirty seconds each. If he
   hesitates, cut his half down rather than teaching him more — a shorter confident half beats a
   longer shaky one.
3. **Full run.** You present five minutes, he presents two, then you take eight hostile questions
   together and practise the handoff out loud.

## Cut list, if time runs short

If B cannot hold his half, reduce it to three answers only: what the project does, where the data
came from, and what comes out. Then he opens, hands over, and closes. A three-answer partner who
is solid is better than a six-answer partner who stumbles.
