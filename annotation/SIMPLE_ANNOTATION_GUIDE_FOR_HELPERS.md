# Super Simple Annotation Guide (for beginners)

This guide explains everything step by step. You do NOT need any technical background.

## 1) What is this task?
You will help check 180 sentence pairs for a university project.

Each row has two sentences:
- **Premise** = Sentence 1 (the information we give you)
- **Hypothesis** = Sentence 2 (the sentence you must judge)

Your question for every row:
**"If Sentence 1 is true, is Sentence 2 definitely true too?"**

If definitely true -> write **Yes**.
If not definitely true -> write **No**.

## 2) The most important rule
Do NOT answer based on real life, common sense guesses, or what usually happens.
Only answer based on what the sentence guarantees.

Bad thinking: "This probably happened in real life."  (WRONG)
Good thinking: "The first sentence forces the second sentence to be true." (RIGHT)

## 3) Easy examples

### Example A (Answer = Yes)
- Premise: "The customer bought a sedan."
- Hypothesis: "The customer bought a car."
- Why Yes: Every sedan is a car. So if they bought a sedan, they definitely bought a car.

### Example B (Answer = No)
- Premise: "The runner collapsed after crossing the finish line."
- Hypothesis: "The runner had a heart attack."
- Why No: A heart attack is possible, but there are many other reasons. It is NOT guaranteed.

### Example C (Answer = No)
- Premise: "Tom believes that the shop is open."
- Hypothesis: "The shop is open."
- Why No: Tom can believe something that is wrong.

### Example D (Answer = Yes)
- Premise: "Maria did not regret leaving early."
- Hypothesis: "Maria left early."
- Why Yes: You can only regret something you actually did.

### Example E (Answer = No)
- Premise: "The child did not eat a fruit."
- Hypothesis: "The child did not eat an apple."
- Why No: Maybe the child ate an apple (an apple is a fruit). So the first sentence does not guarantee the second.

## 4) What you receive
You will receive one of these files (XLSX is easiest):
- `annotation_template_blind_options.xlsx` (recommended for Excel/Google Sheets — has dropdowns)
- `annotation_template_blind.csv` (simple table file)

CSV means a simple table file. It opens in Excel or Google Sheets.

The file has these columns:
- `id` = row number/code (do not touch)
- `premise` = Sentence 1
- `hypothesis` = Sentence 2
- `annotator_label` = YOUR answer goes here (Yes or No)
- `confidence_1to5` = how sure you are (optional)
- `notes` = optional note

## 5) How to open the file

### Easiest: Excel file (.xlsx)
1. Save `annotation_template_blind_options.xlsx` on your Desktop.
2. Double-click it to open in Excel.
3. Read the "Instructions" tab, then go to the "Annotation" tab.
4. Use the dropdown in `annotator_label` to pick Yes/No.


### Option A: Microsoft Excel (Windows)
1. Save the file on your Desktop.
2. Open Excel.
3. Click **File** -> **Open** -> **Browse**.
4. Find `annotation_template_blind.csv`.
5. If you don't see it, change file type to "All Files (*.*)" or "Text Files (*.csv)".
6. Click Open.
7. If Excel asks how to import: choose **Delimited**, then **Comma**, then Finish.
8. You should now see columns: id, premise, hypothesis, annotator_label, confidence_1to5, notes.

### Option B: Google Sheets
1. Go to https://sheets.google.com
2. Click **Blank** or open a new sheet.
3. Click **File** -> **Import**.
4. Click **Upload** and select `annotation_template_blind.csv`.
5. Choose "Replace spreadsheet" or "Insert new sheet".
6. Click **Import data**.

## 6) How to do the work (row by row)
For each row:
1. Read the `premise` carefully.
2. Read the `hypothesis` carefully.
3. Ask: "Is the hypothesis 100% guaranteed by the premise?"
4. Type `Yes` or `No` in `annotator_label`.
5. Optionally type confidence:
   - 5 = very sure
   - 4 = sure
   - 3 = medium
   - 2 = unsure
   - 1 = guessing
6. If confusing, write a short note in `notes`.

## 7) Rules you must follow
- Work alone. Do not talk to the other annotator.
- Do not use ChatGPT, Gemini, or any AI.
- Do not search for answers.
- Do not skip rows. All 180 rows must be filled.
- Only write `Yes` or `No` (not yes/no/maybe/true/false).
- Do not delete or edit id/premise/hypothesis.

## 8) Common mistakes (avoid these)
- WRONG: "The heart attack is likely, so Yes." -> Correct is **No** because not guaranteed.
- WRONG: "People usually mean that." -> Use sentence meaning only.
- WRONG: leaving blank rows.
- WRONG: writing "Maybe".
- WRONG: changing the premise/hypothesis text.

## 9) Save your work
- Excel: Click **File -> Save As**. Keep format as CSV.
- Name your file: `annotator_YOURNAME.csv` (example: `annotator_ali.csv`)
- Save every 20-30 rows so you don't lose work.

## 10) Before you send it back
Check this:
- [ ] All 180 rows have Yes or No in `annotator_label`
- [ ] No row is blank
- [ ] You did not change id/premise/hypothesis
- [ ] File name has your name

## 11) How to send
Send the finished CSV file back by email/WhatsApp/Telegram as a file attachment.

## 12) If you are confused
If a sentence is confusing:
- still choose the best answer (Yes or No)
- set confidence to 1 or 2
- write a short note in `notes`

Thank you for helping!
