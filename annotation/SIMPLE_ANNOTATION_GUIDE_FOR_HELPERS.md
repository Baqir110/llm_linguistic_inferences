# Simple Annotation Guide (for helpers)

Hi — thank you for helping! This is a small labeling task for a university project.

## What you need to do
You will read **180 short sentence pairs**. For each pair, decide if the second sentence **must be true** when the first sentence is true.

- **Premise** = the first sentence (the given information)
- **Hypothesis** = the second sentence (the claim to judge)

Your job: write **Yes** or **No** for each row.

## The rule (very important)
Answer based on **logic/meaning**, NOT on what is usual in real life.

### Mark **Yes** when:
The hypothesis must be true if the premise is true.
Example:
- Premise: "The customer bought a sedan."
- Hypothesis: "The customer bought a car."
- Answer: **Yes** (a sedan is always a car)

### Mark **No** when:
The hypothesis is only possible, likely, common, or guessed from world knowledge.
Example:
- Premise: "The runner collapsed after crossing the finish line."
- Hypothesis: "The runner had a heart attack."
- Answer: **No** (possible, but not guaranteed)

Another **No** example:
- Premise: "Tom believes that the shop is open."
- Hypothesis: "The shop is open."
- Answer: **No** (Tom may be wrong)

## What to fill in
Open the file: `annotation_template_blind.csv` (best) or `annotation_template.csv`. Excel or Google Sheets works.

Fill only these columns:
- `annotator_label`: write `Yes` or `No` (only these two)
- `confidence_1to5`: 1 = very unsure, 5 = very sure (optional but helpful)
- `notes`: only if something is confusing (optional)

Do **NOT** change:
- `id`, `premise`, `hypothesis` (and do not add extra columns)

## Step-by-step (dummy-proof)

1. **Get the file** from me: `annotation_template_blind.csv`.
2. **Make your own copy** and rename it:
   - `annotator_A.csv` (or use your name, e.g. `annotator_sara.csv`)
3. **Open it**:
   - Excel: right-click file -> Open with Excel. If text looks weird, use Data -> From Text/CSV.
   - Google Sheets: File -> Import -> Upload.
4. **Do rows one by one**:
   - Read Premise.
   - Read Hypothesis.
   - Ask yourself: "If the premise is true, is the hypothesis 100% guaranteed?"
   - If 100% guaranteed -> `Yes`
   - If not guaranteed / just likely -> `No`
5. **Save often** (every 20-30 rows).
6. **When finished**, send back your CSV file.

## Important rules
- Work **alone**. Do not discuss answers with the other annotator.
- Do not use ChatGPT/AI to label.
- Do not guess based on "what usually happens". Use only the sentence meaning.
- If you are unsure, still pick `Yes` or `No` and put confidence `1` or `2`.
- Please complete all 180 rows.

## Quick checklist before sending
- [ ] All 180 rows have `annotator_label` filled (`Yes` or `No`)
- [ ] You did not change the premise/hypothesis/id columns
- [ ] File name is your annotator name (example: `annotator_A.csv`)

## Time estimate
About 45-90 minutes.

## Message you can send to the other annotator
"Hi! Can you help label 180 sentence pairs for my uni project? For each row, answer Yes/No: if the first sentence is true, must the second also be true? Please answer by meaning/logic, not by what is common in real life. Fill only the `annotator_label` column (and optional confidence). Don’t use AI and don’t discuss with me/others. Thanks!"
