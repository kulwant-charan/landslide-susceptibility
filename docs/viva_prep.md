# Viva preparation — Landslide Susceptibility Mapping (Himachal Pradesh)

Everything here is drawn from what the system actually does and what actually went wrong
while it was built. Nothing is invented: a made-up struggle collapses on the second
follow-up question, and panels find it fast. What follows is a true account you can defend
because every number is reproducible with one command.

---

## 1. The 90-second opening (say this first)

> "I built a landslide susceptibility map for Himachal Pradesh. The question it answers is:
> given terrain, rainfall and drainage, which parts of the state resemble places that have
> already failed? It uses 5,905 mapped landslides from the Geological Survey of India, thirteen
> environmental layers on a 65-metre grid, and compares three classifiers.
>
> The part I would draw your attention to is not the accuracy. The best model scores 0.988 on
> spatial cross-validation, which is far too high to be believable. So I tested it: I held out
> whole districts, I held out an entire year of landslides the model had never seen, and finally
> I removed the covariates that describe human access rather than physical terrain. That last
> test pulls the score down to 0.849. That gap — 0.14 of AUC — is how much of the map is really
> 'where landslides get reported' rather than 'where slopes fail'. That distinction is the
> contribution of the project."

Why this works: it opens with the question, states the evidence, and voluntarily attacks its
own headline number. Panels reward the candidate who names the weakness first.

---

## 2. The narrative arc — five real decisions

Present these in order. Each is a genuine decision made during the build, with a real trade-off.

### 2.1 The inventory problem (the first wall)

A susceptibility model is only as good as its landslide inventory. Indian landslide data is not
published as a clean machine-readable table by any single portal.

What was actually done: the state's inventory exists as GSI records, which are distributed
through a published research dataset (Chand et al., Mendeley Data `10.17632/mxpg845z62`,
CC BY 4.0). The first attempt used a media-derived catalogue — the NASA Global Landslide
Catalog — which gave only 194 usable points for Himachal and is biased toward roads and
tourist towns. Switching to the agency inventory took the count to 6,539 records and 5,701
distinct grid cells after de-duplication.

Answer if asked "why not Bhukosh directly": the GSI Bhukosh portal serves the inventory for
viewing, not as a bulk tabular download for a student account; the published dataset is the
same source in usable form, with attribution.

### 2.2 The resolution problem

Rainfall from ERA5 is ~16 km, rivers are vector lines, the DEM is a raster. They must share one
grid or the model compares apples to oranges.

Choice: 65 m, taken from the DEM tiles' native resolution at zoom 11. Not 30 m, for two reasons
worth stating out loud:

- the rainfall layer would be upsampled from 16 km, so a 30 m cell would carry a false
  impression of precision — you would have 30 m pixels with 16 km rainfall;
- 30 m over Himachal is ~100 million cells, which does not fit the compute budget of a
  single-machine project.

So the grid is set by the coarsest layer that still needs to vary inside a slope, and the
limitation is written down rather than hidden. "I chose 65 m because it matches the DEM and does
not pretend the rainfall is finer than it is" is a good answer; "30 m was too slow" is a weak one.

### 2.3 The validation problem (the one most projects get wrong)

Standard practice in student work is a random train/test split. That is wrong here: neighbouring
pixels share almost identical terrain, so with a random split the model is tested on rows it has
effectively already seen.

What was done: samples are grouped into ~8 km spatial blocks, and whole blocks are held out
(GroupKFold). Then two stronger tests were added:

- **leave-district-out**: train without an entire district, test inside it (12 districts);
- **unseen year**: remove every 2023 event from training and ask whether the model ranks those
  54 events above background.

The honest sub-finding: on this dataset the random-versus-spatial gap turned out to be small
(0.931 → 0.914 for random forest). That was not the expected result, and it is reported as
measured. Do not claim spatial validation "rescued" the accuracy — claim it is the correct
protocol and quote the number.

### 2.4 The suspicious AUC (the heart of the project)

The model scored 0.988. That is not credible for landslide susceptibility — published studies
report 0.80–0.95. So the number was interrogated rather than published:

1. **Permutation test.** Shuffle the labels and re-run: AUC collapses to 0.495. So there is no
   trivial leak in the code.
2. **Block-size sweep.** Grow the held-out blocks from 8 km to 60 km: AUC moves 0.988 → 0.983.
   So it is not spatial autocorrelation either.
3. **Background sweep.** Four different ways of drawing pseudo-absences (uniform, elevation-
   matched, accessibility-matched, terrain-eligible): 0.985–0.991. So it is not easy negatives.
4. **Ablation.** Remove covariates one family at a time:
   full 0.988 → no road distance 0.985 → no road, no river 0.981 → terrain and rainfall only 0.849.

Conclusion: the model was largely recognising the road network. 58% of GSI records lie within
250 m of a major road — because road cuts trigger landslides *and* because surveyors map what
they can reach. Both effects are real, and no study with this inventory can separate them
without field data.

This is the strongest thing in the project. It is a genuine piece of scientific reasoning:
score too good → form hypotheses for why → test each → find the cause → quantify it.

### 2.5 The engineering problems (brief, but they show you built it)

- 25 million cells do not fit comfortably in memory: inference is streamed in 400-row blocks
  and each covariate is written to disk as its own array.
- A browser cannot display a 5,000-pixel overlay smoothly: the web map uses a downsampled RGBA
  overlay while the GeoTIFF keeps full resolution.
- The GeoTIFF is stored as scaled int16 rather than float32, which took it from ~200 MB to 19 MB
  without losing anything a map reader needs.
- A temporal-leakage bug: the first version of the 2023 hindcast drew its test background from
  rows that were also in training, which inflated AUC to 0.998. Fixed by splitting background
  by spatial block; the honest number is 0.994 on n=3,376.

---

## 3. Twenty questions they will ask

Short answers. Learn the mechanism, not the sentence.

**Data**

1. *Where did the landslide data come from and how reliable is it?*
   GSI inventory (6,539 records) via a published dataset. Reliability caveat: it records
   mapped, reported landslides — concentrated along roads and settled valleys. De-duplicated to
   one sample per grid cell; 5,701 cells used.

2. *Why pseudo-absences instead of real non-landslide points?*
   Nobody maps where a landslide did *not* happen. Standard practice in presence–background
   modelling is to sample background points and interpret the output as relative susceptibility,
   not probability. Stated as a limitation.

3. *Why did you match the background on elevation and road distance?*
   Otherwise the model learns "high alpine terrain has no records" — true of the survey, not of
   the physics. Matching removes the easiest shortcut. It barely changed the score here (0.985
   to 0.988), which is itself reported.

4. *What is the analysis unit?*
   A 65 m raster cell; ~25.3 million cells inside the state, 13.3 million of them inside the
   Himachal boundary.

**Features**

5. *Why these thirteen covariates?*
   Three families: terrain form (elevation, slope, aspect as northness/eastness, curvature,
   relief over 2 km, topographic position over 6 km), water (distance to river, drainage),
   climate (annual and monsoon rainfall, 1-day maximum, heavy-rain days) and access (distance to
   major road). They follow the conditioning factors used in the published Himachal literature.

6. *Why aspect as two numbers instead of one?*
   Aspect is circular: 359° and 1° are one degree apart but numerically far. Splitting into
   northness = cos(aspect) and eastness = sin(aspect) makes it usable by a model.

7. *How is slope computed?*
   Horn's 3×3 operator on the DEM: the eight neighbours weighted 1-2-1 give the east–west and
   north–south gradients, and slope is the arctangent of their magnitude. It must be computed in
   metres, not degrees, or the cell is not square in real distance and slope is wrong by the
   cosine of latitude.

8. *Why is curvature signed and log-scaled?*
   A raw Laplacian is heavy-tailed; clipping it at a fixed bound saturated most of the state at
   the limit and turned the layer into a crude flag. A signed log transform keeps the ordering
   without the saturation.

**Method**

9. *Why three models?*
   A linear baseline (logistic regression) to show what a straight-line relationship can do, a
   random forest, and gradient boosting. The linear model is not a straw man: it is the check
   that the tree models' advantage is real.

10. *Why did logistic regression fail so badly across districts (0.487)?*
    Its decision boundary is global and monotone. Districts differ in their combination of
    elevation, rainfall and relief, so a single weighted sum does not transfer. The tree models
    can represent interactions and thresholds, which is why they hold up (0.967).

11. *What does SHAP give you that feature importance does not?*
    Direction and per-prediction attribution. Importance says distance-to-road matters; SHAP says
    for *this* location, being 90 m from a road pushed the score up by 1.4 log-odds.

12. *How did you choose the classification thresholds?*
    Quantiles of the predicted surface (20/40/60/80), so each class holds 20% of the mapped area
    and classes are comparable between models. Reported explicitly, because a different rule
    gives a different map from the same probabilities.

**Validation and results**

13. *Isn't 0.988 too good?*
    Yes — that is the finding. See section 2.4. The defensible number is 0.849 without the
    accessibility covariates.

14. *What is the difference between your three validation tests?*
    Spatial blocks: same region, different patches — the standard protocol. Leave-district-out:
    a genuinely different area — tests extrapolation. Unseen year: same area, later events —
    tests temporal transfer.

15. *Why does the 2023 test only use 54 events?*
    Only 483 of the 6,539 records carry a year at all, and 2023 has 56. Small n, so a bootstrap
    confidence interval is reported (0.99–1.00). Its value is direction, not precision.

16. *How do you know the map is right where there are no records?*
    You do not. That is the fundamental limit of an inventory-driven model, and the reason the
    terrain-only model is shown alongside: it is the estimate that does not depend on where
    surveyors went.

**Judgement**

17. *What would you do with another six months?*
    Field-verified or InSAR-derived inventory to break the reporting bias; lithology, soil and
    land-cover covariates; a rainfall-triggered event model rather than a static map; and a
    proper uncertainty surface from an ensemble.

18. *Is this an early-warning system?*
    No. It is static susceptibility for planning and prioritisation. Warning needs rainfall
    thresholds, antecedent moisture and a real-time feed — explicitly out of scope.

19. *What is the biggest weakness of the project?*
    The inventory's spatial bias. It is measured (the ablation) but not removed. Saying this
    before they say it is worth more than any accuracy figure.

20. *Why does Kaza show high susceptibility in a cold desert?*
    Because the town sits on a valley floor beside a road and a river, and the full model weights
    those heavily. The terrain-only estimate for Kaza is much lower — 0.39 — which is why both
    numbers are shown in the interface. It is an honest demonstration of the bias, not a bug
    being excused.

---

## 4. Three things to never bluff

- **A number you cannot reproduce.** If unsure, say "I would have to check the exact figure —
  it is in the metrics file" and move on. That is a normal, respectable answer.
- **The authorship question.** If asked how much of the code you wrote, be accurate and
  specific about what you built, what you directed, and what you verified. Vague answers are
  what get students into trouble; precise ones rarely do.
- **Anything about a specific paper.** Do not invent citations. Say which paper the method
  follows and what it concluded, or say you would need to check.

---

## 5. Live demo order (five minutes, no dead air)

1. Map tab — say what the colours mean, note that classes are quantile bands.
2. Click Manali's pin: 1.00 full model, and read out the terrain-only number next to it.
3. Click Kaza: the contrast is the whole project in one click.
4. Validation tab — point at the ablation bar chart and give the 0.988 → 0.849 sentence.
5. Open the places table and sort by probability: shows it works at state scale, not one pin.

If the projector fails: the four figures in `outputs/figures/` tell the same story on paper.

---

## 6. Numbers to have on the tip of your tongue

| Thing | Value |
|---|---|
| Inventory | 6,539 GSI records → 5,905 in area → 5,701 cells |
| Grid | 65 m, 4,970 × 5,097 cells, 13.3 M inside the state |
| Covariates | 13 |
| XGBoost | 0.988 block CV · 0.967 district holdout · 0.994 on 2023 |
| Random forest | 0.927 · 0.829 · 0.931 |
| Logistic regression | 0.629 · 0.487 · 0.648 |
| Ablation | 0.988 → 0.985 → 0.981 → **0.849** |
| Records near a road | 58% within 250 m |
| Model disagreement | RF vs XGB differ on 53% of cells; high zones overlap 65% |
| 2023 events held out | 54 |
