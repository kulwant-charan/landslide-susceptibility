# Presenter notes — dataset and study design

Prepared for the second presenter on a two-person submission. This half is deliberately factual:
counts, sources, cleaning rules and layer definitions. Nothing here requires understanding how the
model works, and every answer can be memorised in one evening.

**Scope of this half.** You open the presentation, explain what the project is, where the data came
from, how it was cleaned, what the thirteen input layers are, why the grid is 65 metres, and what
the system produces. You then hand over for the modelling section.

**What you are not expected to answer.** Anything about accuracy scores, cross-validation schemes,
SHAP values, thresholds or calibration. Those belong to the other presenter, and there are
hand-over lines at the end of this document for exactly that.

---

## 1. What the project is

Say this in your own words, roughly as written:

> "We mapped landslide susceptibility for Himachal Pradesh. The question is: which parts of the
> state resemble places that have already failed? We answer it from terrain, rainfall, drainage and
> road proximity, using roughly six thousand mapped landslides as evidence, and we deliver a map
> plus a dashboard where any town can be looked up."

Three ideas to hold on to if asked to expand:

- **Susceptibility**, not prediction: the output is a relative ranking of places by how much they
  resemble past failures, not a statement that a landslide will happen.
- **Evidence-based**: the map is learned from where landslides have already been recorded, not drawn
  by hand from expert opinion.
- **Static, not real-time**: it does not warn about an approaching storm; it supports planning.

---

## 2. Where the landslide data came from

> "The landslide records are the Geological Survey of India's inventory for the state, distributed
> through a published research dataset under a CC-BY licence. It gives 6,539 records, each with
> coordinates, district, material and movement type."

If asked why not a public catalogue:

> "Our first attempt used the NASA Global Landslide Catalog, which is compiled from news reports. For
> Himachal it yielded only 194 usable points, and those cluster along roads and tourist routes
> because that is what gets reported. The state inventory has thousands of geologist-mapped records,
> which is what made the study viable."

Useful supporting numbers: 6,539 records in the source inventory; 5,905 after restricting to the
study area; 5,701 distinct grid cells after de-duplication.

---

## 3. How the data was cleaned

Three steps, in this order. Say them as a sequence — panels like hearing a procedure.

1. **Drop records with unusable coordinates.** A record with no location cannot be placed on a map.
2. **Restrict to the study area.** The inventory has records outside Himachal's boundary; those were
   removed, leaving 5,905.
3. **De-duplicate to one record per grid cell.** Several records can describe the same slope failure
   at slightly different coordinates. Left in, they would let one hillside count ten times, so each
   65-metre cell contributes at most one observation. That leaves 5,701.

Why de-duplication matters, if asked: without it the model learns "this particular spot has many
records" instead of "this kind of terrain fails". It also makes the accuracy figures honest,
because the same failure can no longer appear in both training and testing.

---

## 4. The thirteen environmental layers

| Group | Layers | What each one captures | Source and resolution |
|---|---|---|---|
| **Terrain form** | Elevation | Altitude, which controls temperature and vegetation | SRTM/Copernicus DEM, 65 m |
| | Slope | Steepness — the single most direct control on failure | Derived from the DEM |
| | Aspect, as northness and eastness | Which way the slope faces; wetter, shaded aspects behave differently | Derived from the DEM |
| | Curvature | Whether the surface is concave (collecting water) or convex (shedding it) | Derived from the DEM |
| | Relative relief, 2 km | How much the ground rises and falls nearby | Derived from the DEM |
| | Topographic position, 6 km | Whether a cell sits in a valley, mid-slope or on a ridge | Derived from the DEM |
| **Water** | Distance to river | Rivers undercut slope toes and concentrate water | OpenStreetMap waterways |
| | Drainage density | How dissected the surrounding terrain is | OpenStreetMap waterways |
| **Climate** | Annual rainfall | Total water input | ERA5 reanalysis, 2018–2023 |
| | Monsoon rainfall, June–September | The season when failures actually happen | ERA5 reanalysis |
| | Maximum one-day rainfall | The extreme that triggers individual events | ERA5 reanalysis |
| | Heavy-rain days, 50 mm or more | How often the trigger occurs | ERA5 reanalysis |
| **Access** | Distance to major road | Road cuts remove support from a slope | OpenStreetMap roads |

The sentence to use when presenting the table:

> "Each layer answers a physical question — how steep the ground is, how water arrives at it, how
> much rain falls on it, and how close the nearest road cut is."

---

## 5. Why a 65-metre grid

> "The grid matches the elevation data. Finer would be dishonest: the rainfall layer is about
> sixteen kilometres across, so a thirty-metre pixel would carry sixteen-kilometre rainfall and look
> more precise than it is. And thirty metres over the whole state is around a hundred million
> cells, which a single machine cannot handle."

The three numbers worth remembering: 65 m cell size; rainfall ~16 km; 30 m over Himachal ≈ 100
million cells.

---

## 6. What the system produces

> "Every cell in the state gets a susceptibility value. The values are grouped into five classes —
> very low to very high — and exported as a GIS file that opens in QGIS or ArcGIS. There is also a
> dashboard where you can click any town and see its class and the factors behind it."

Mention that the classes are quantile bands: each class holds twenty per cent of the mapped area, so
"very high" means the most susceptible fifth of the state, not an absolute probability.

---

## 7. The five questions you will be asked

**Q: How many landslide records do you have?**

6,539 in the source inventory; 5,905 after restricting to the study area; 5,701 after
de-duplicating to one per grid cell.

**Q: Why the state inventory rather than a public news-based catalogue?**

The catalogue gave 194 usable points for Himachal and over-represents roads and towns, because it is
compiled from news reports. The state inventory is mapped by geologists and has thousands of points.

**Q: Why did you de-duplicate?**

Multiple records can describe the same failure. Left in, they would over-weight individual hillsides
and let the same slide appear in both training and test data.

**Q: Why 65 metres and not 30?**

The rainfall layer is about 16 km, so finer cells would not carry finer rainfall, and 30 m over the
state is about a hundred million cells — beyond our compute budget.

**Q: What is a covariate?**

An input variable describing the environment at a location. Ours are terrain, rainfall, drainage and
road proximity. The model learns how they combine at places that have failed.

---

## 8. Handing over

Use one of these and stop talking — do not fill the silence.

- "That is the modelling side — my partner will take it."
- If pressed once: "I can tell you what the layer is and where it came from; how the model uses it
  is his part."
- Never guess a number. "It is in the results table — we can come back to it" is a good answer and
  costs nothing.

---

## 9. Numbers to know cold

| Item | Value |
|---|---|
| Landslide records in the source inventory | 6,539 |
| After restricting to the study area | 5,905 |
| Distinct grid cells used | 5,701 |
| Grid cell size | 65 m |
| Environmental layers | 13 |
| Study area | Himachal Pradesh, 12 districts |
| Rainfall source and period | ERA5 reanalysis, 2018–2023 |
| Classes on the map | 5, equal-size quantile bands |

---

## 10. Rehearsal

1. Read sections 1 to 6 aloud twice, then once without the page.
2. Have your partner ask the five questions in section 7 in random order. Answer each within thirty
   seconds.
3. Practise the hand-over out loud. It should feel like a sentence, not an apology.

If time is short, keep only three answers — what the project is, where the data came from, what the
system produces — and hand over immediately after. A short, confident half is worth more than a long,
hesitant one.
