# How this project was built

A narrative of the work, start to finish: what was attempted, what failed, what the failures
forced, and why the final system looks the way it does. No code — for that, the repository is the
reference. This is the account you would give if someone asked "walk me through how you actually
did this".

---

## 1. Where it started

The proposal set the aim: map landslide susceptibility for Himachal Pradesh with machine learning,
compare models, explain them, and put the result behind an interactive map. That is a clear goal
and a well-trodden research design, so the hard part was never "which algorithm". The hard part was
everything underneath: getting data that could carry the claim, putting incompatible layers on one
grid, and validating in a way that would survive a sceptical reader.

The first decision was therefore not about modelling at all. It was to treat the project as a
pipeline — five stages, each with an artefact on disk that the next stage consumes — so that a
mistake could be traced to one stage instead of poisoning everything.

---

## 2. Finding an inventory worth building on

A susceptibility model learns from places that have already failed. Without a credible inventory
there is nothing to learn from, only a map drawn by opinion.

The first attempt used the NASA Global Landslide Catalog, which is compiled from news reports. It is
free, well documented and easy to join to coordinates — and for Himachal it produced 194 usable
points. Two problems appeared immediately. The count was too small to train three models on, and the
spatial pattern was suspicious: the points clustered on highways and around hill stations, because
that is where newspapers report landslides from. A model trained on it would learn where reporters
drive.

The replacement came from a different direction: the state's own Geological Survey of India
inventory, which is not published as a bulk download but circulates through a research dataset
distributed under a Creative Commons licence. It contains 6,539 records with district, material and
movement type. After restricting to the study area and collapsing duplicates to one point per grid
cell, 5,701 locations remained — thirty times more than the news catalogue, and mapped by
geologists rather than journalists.

That lesson stayed with the project: the inventory is the weakest link, and swapping it changed the
question from "can this be modelled" to "what is this model actually learning".

## 3. Choosing the grid before choosing the model

Four data sources had to coexist: a raster elevation model, rainfall from a reanalysis model, river
and road networks as vector lines, and a state boundary as a polygon. They arrive in different
resolutions, different formats and different coordinate conventions. Nothing works until they share
one grid.

Two constraints decided the cell size. The elevation tiles at this zoom give 65 metres natively.
The rainfall layer is roughly sixteen kilometres across — sixty times coarser. A 30-metre grid would
have been possible for the terrain but dishonest overall: it would have produced 30-metre pixels
carrying 16-kilometre rainfall, and a reader would have believed the footnote less than the image.
The other constraint was arithmetic: 30 metres over the whole state is about a hundred million
cells, and single-machine inference on that is not a student project, it is a cluster job.

Sixty-five metres was therefore the resolution at which every layer was still internally honest.
The resulting grid is 4,970 by 5,097 cells, of which about 13.3 million fall inside Himachal.

## 4. Building the thirteen layers

Each covariate answers a physical question, and the layers were built in that spirit rather than as
a feature dump.

From the elevation surface came slope, aspect split into northness and eastness, curvature, relative
relief over two kilometres, and topographic position over six. Slope and aspect use Horn's
three-by-three operator, which is the standard way to estimate a gradient on a raster; curvature
came out of a Laplacian. Aspect needed an extra step: degrees are circular, so 359° and 1° are one
degree apart but numerically far, and the model would treat them as opposites. Splitting the compass
into a north–south and an east–west component removes the discontinuity.

Rainfall came from a reanalysis archive as daily totals for 2018 to 2023, sampled on a coarse
lattice and interpolated onto the fine grid. Four summaries were kept: the annual total, the monsoon
total, the mean annual one-day maximum, and the count of days above fifty millimetres. The last two
matter more than the annual total, because landslides are triggered by short intense bursts, not by
average conditions.

Rivers and roads came from OpenStreetMap. Both are line features and the model needs a distance, so
each way was densely interpolated before being burned into the raster — at 65 metres, plotting only
the raw vertices leaves a dotted line and inflates every distance by kilometres. A distance
transform then gives kilometres to the nearest feature.

Each of these steps writes one array to disk. That choice is what made the rest of the project
workable: features could be recomputed individually, inspected individually, and removed
individually when the ablation came later.

## 5. Turning points into a training set

Positives were straightforward once the inventory existed: sample every layer at each landslide
record, then keep one record per cell.

Negatives were the interesting part. Nobody maps where a landslide did *not* happen, so a
susceptibility model has to invent them — "pseudo-absences", drawn from places that have no record.
Where they are drawn from decides the difficulty of the whole exercise. The first version drew them
uniformly across the state, which made the task trivial: most of Himachal is high alpine terrain
where no inventory has ever recorded a landslide, so the model could score highly by learning
"above four thousand metres, no records exist". That is true of the survey, not of the physics.

The final design matches the background to the events on two axes — elevation and distance to road —
and restricts candidates to terrain where a landslide is physically plausible. Each candidate is
weighted so the drawn background reproduces the events' elevation profile. After matching, the
median background sits at 1,160 metres against the events' 1,349, and the median distance to a road
is 0.44 km against the events' 0.09 km. Closer, but not identical — and that residual difference is
part of the finding, not a flaw to be tuned away.

## 6. The number that was too good

Three classifiers were trained: logistic regression as an interpretable baseline, a random forest,
and gradient boosting. With samples grouped into eight-kilometre blocks and whole blocks held out,
the boosted model scored 0.988.

That is not a result, it is an alarm. Published susceptibility studies on Himalayan terrain report
0.80 to 0.95. A score of 0.988 means either the problem is trivial or something is leaking, and a
project that publishes it without asking is a project that has not understood its own data.

So the number was interrogated, one hypothesis at a time.

First, was it a code leak? Shuffling the labels and re-running the same pipeline gave 0.495 — pure
chance. The code was not leaking.

Second, was it spatial autocorrelation — neighbouring cells sitting on both sides of the split?
Growing the held-out blocks from eight kilometres to sixty barely moved the score, from 0.988 to
0.983. Not that either.

Third, was it the background design? Four defensible ways of drawing pseudo-absences gave 0.985 to
0.991. The same answer every time.

Fourth, what happens if the covariates that describe human access are removed? Dropping road
distance gave 0.985. Dropping river distance as well gave 0.981. Dropping curvature too — leaving
terrain and rainfall only — gave 0.849.

That was the answer. A tenth of the score, and by far the most impressive part of it, came from
knowing where roads are. And there is a reason: 58% of the inventory's records sit within 250
metres of a major road. Roads cut into slopes and trigger failures; and roads are also where
geologists can reach. The two effects cannot be separated with this inventory, and no amount of
modelling will separate them.

The project's contribution shifted at that moment. It stopped being "a susceptibility map of
Himachal" and became "a susceptibility map of Himachal, plus a measurement of how much of such a map
is survey geography rather than physics". The second is defensible; the first is what everyone else
submits.

## 7. Validation that tries to break the map

One test is not validation, so three were run, each answering a different question.

Spatial block cross-validation asks: does the model work in patches it has not seen, within the same
region? That is the standard protocol and the fairest comparison between models.

Leave-one-district-out asks: does it work in a district it has never seen at all? This is harder,
and it caught the linear model out completely — logistic regression scored 0.487 there, worse than
flipping a coin, because its single global weighting does not transfer between districts whose
terrain and rainfall differ. The tree models scored 0.967.

The unseen-year test asks: does it work on events that happened later? Every 2023 event was removed
from training and then ranked against background. Fifty-four events, a bootstrap confidence interval,
and a score of 0.994. Small sample, but it is the only test that resembles the real use of such a
map — trained on the past, applied to the future.

## 8. Drawing the map

Mapping the state meant evaluating the model on 25 million cells. That does not fit comfortably in
memory alongside thirteen covariate layers, so inference streams the grid in horizontal strips and
writes the result into one array.

The raw output was too speckled to read: pixel-level noise from the terrain layers produced a
salt-and-pepper map that looked like an error. A light focal smoothing over roughly eight hundred
metres fixed it without moving the broad pattern, and is a standard step in published maps.

Classes were then cut at quantiles of the predicted surface, so each of the five bands holds a fifth
of the mapped area. The alternative — fixed probability thresholds — would have produced a map that
is almost entirely one colour, because the probabilities cluster low. Quantiles were chosen and
stated explicitly, since a different rule gives a different map from the same numbers.

Export was a GeoTIFF: probability in one band, class in the other, with a proper transform and
coordinate system so it opens correctly in QGIS or ArcGIS. Stored as scaled integers rather than
floats, which took the file from roughly two hundred megabytes to nineteen without losing anything a
reader needs.

## 9. Making it usable

A map that only a GIS analyst can open is half a deliverable, so the last stage was a dashboard:
the state map with the inventory overlaid, a panel that assesses any coordinate, the validation
results, and the honest limitations.

Three decisions there were driven by what the data actually is. Town pins were added because "is my
district safe" is the question a non-specialist actually asks, and the answer had to be one click
away. Each pin carries a second number — the estimate from the terrain-only model — because the full
model rates almost every valley town "very high" for the reasons established in section 6, and
hiding that would have been the dishonest choice. And the map draws a downsampled overlay image
rather than the full raster, because a browser cannot render a five-thousand-pixel overlay smoothly.

## 10. What broke on the way

An honest account of the failures, because they are the part that teaches.

The first sampler multiplied a column vector by a row vector and silently produced a matrix; every
point in the batch received the same mixed-up features, and the models dutifully reported perfect
accuracy on nonsense. It was caught by comparing sampled elevations against known towns — Shimla,
Manali, Kaza — and noticing that all of them returned roughly the same value.

Curvature was initially clipped at a fixed bound to control its heavy tail. The clip saturated
almost the entire state at the limit, turning a continuous layer into a three-value flag. It was
replaced with a signed logarithmic scaling that preserves order without saturation.

The first version of the unseen-year test drew its test background from rows that were also in the
training set — a textbook leakage. It reported 0.998 and was wrong. Splitting the background by
spatial block brought it to the honest figure.

The river and road downloads failed intermittently: the public Overpass servers rate-limit and
return 502s under load. The first version simply crashed; the shipped version retries across three
mirrors with backoff, which is why the pipeline survives a bad evening on the OpenStreetMap side.

And on the deployment side, the dashboard was first started as a plain background process, which
died whenever the machine went idle. It now runs under a process manager, and the map's sizing was
fixed after a widget accepted a value it did not understand and collapsed to zero width.

## 11. What the project is, in one paragraph

A reproducible pipeline that turns four open geodata sources into a 65-metre susceptibility surface
for Himachal Pradesh; three classifiers compared under spatial, district-level and temporal
validation; an ablation that separates physical susceptibility from survey geography; and a
dashboard that lets a non-specialist ask about a specific place. The strongest claim it makes is not
its accuracy — it is that it can tell you how much of that accuracy is real.
