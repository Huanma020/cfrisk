# Figure 1 (overview) — prompt for a full redraw with an image model

Status: prepared only. The session that wrote this had no image-generation tool, so
stages 2 and 3 (draft, refinement) were not run. The figure in the paper
(`paper/figures/fig_overview.pdf`) is the code-drawn version from
`scripts/paper_overview.py`, restyled in place.

## Prompt P

A wide, single-row scientific method figure for a NeurIPS paper, aspect ratio about 2.7:1,
white background, flat vector-like academic style, Times New Roman lettering, thin dark
outlines, no shadows, no 3D, no decorative icons. Three rounded panels from left to right,
joined by two short black arrows. Panel headings are bold with a numbered black disc.

Panel 1, "Residual reuse". A small geometric sketch in outcome space. A black dot z. A solid
black arrow labelled a goes from z to a black dot y_obs. A dashed black arrow labelled a'
goes from z to an orange dot Y(a'), the twin outcome. Two hollow grey dots are the model
predictions mu-hat(z,a), next to y_obs, and mu-hat(z,a'), next to a blue dot T_R. A short
grey arrow from each hollow dot to its neighbour shows that the same residual is added. A
dotted orange segment between T_R and Y(a') is labelled "error". Italic footnote: "the twin
outcome exists only in simulation".

Panel 2, "Learn on training tasks". On the left, three stacked white cards labelled Lift,
Can, Square; the front card carries the orange formula e = ||T_R − Y(a')||^2 and the note
"twin outcomes label each error". A grey arrow leads to a small scatter plot, x axis
"feature rank", y axis "error rank", blue points with a rising blue fit line. Italic
footnote: "MetaCFR-S: two members, rank-averaged".

Panel 3, "Rank the target batch". Eight horizontal bars sorted by increasing length, x axis
"predicted risk". The five shortest bars are light blue with a darker blue edge and a blue
bracket labelled "keep T_R"; the three longest are grey hatched with a grey bracket
labelled "defer". Italic footnote: "factual logs only, plus proxy events".

Colours carry meaning and are used consistently: blue (#0072B2) for the method and what is
kept, orange (#D55E00) for the true counterfactual outcome and the error, grey for model
predictions and deferred queries, black for observed quantities. Text must be spelled
exactly as given; no extra labels, modules or arrows.

## Refinement request (stage 3)

Keep layout, objects, labels and arrows. Correct any misspelled label or formula, make all
text the same serif face and legible at 5.5 inch print width, and equalise panel heights.
