# Maintain the documentation

Write in controlled English for a reader with a specific input and goal.
Use [ASD-STE100 Issue 9](https://www.asd-ste100.org/assets/files/ASD-STE100_ISSUE9.pdf) as an editorial model.
This project adapts the rules. A clean lint report cannot establish conformity.

## Select a page type

| Need | Structure | Example |
| --- | --- | --- |
| Learn | One reproducible exercise with a known result | [First sheet](../operator/first-sheet.md) |
| Act | Prerequisites, numbered actions, expected result, failure and recovery | [Reopen a run](../operator/monitor.md) |
| Understand | Intuition, diagram, assumptions, equations, units, implementation and evidence limits | [Winding field](../science/field.md) |
| Find | Exact names, types, constraints, defaults, examples and failure effects | [TIFXYZ](../ref/native-render.md) |

Use one authoritative procedure. Link to it from the stage, manual and API.
Keep the [stage structure](../pipeline/field.md) for inputs, outputs, method, procedure, variants and recovery.

In `How it works`, explain the problem, the method and the assumption that can fail.
Use `Worked example` to show how the result supplies the next stage.
Compare the numbers with the [same patch](../pipeline/README.md#follow-one-patch) in the other stages.

Give each stage a diagram with the input, method, expected result and failure.
Describe the difference in text. Link to the corresponding [notebook](../notebooks/README.md).
Keep the example cells independent. Test both outcomes with `make docs-portal-test`.
Separate historical results from current operating instructions.

## Write a step

1. Name the input and the intended result.
2. Give conditions and warnings before the affected action.
3. Start each instruction with a verb. Give one primary action per step.
4. State an observable result. Specify where to find it.
5. Describe a refusal, pause or invalid result. Explain how to preserve the earlier work.

For example, replace “Check that it looks good” with “Compare the geometry mask with the layer mask.”

Avoid an unsupported claim about the sheet. State the result and the next action.

> The file check returned `PASS`. Compare the candidate with the original CT.

Use a maximum of 20 words in an instruction. Use a maximum of 25 words in a description.
Keep each paragraph to six sentences or fewer.

Preserve necessary formulas, tolerances and exceptions. Expand abbreviations at first use.
Use the [glossary](../glossary.md) for terms. Keep exact UI labels, identifiers, JSON keys and units.
Use uppercase BCP 14 keywords only for approved obligations under the [specification standard](../specification.md).

## Review language and evidence

1. Identify the actor in each instruction. Use the active voice.
2. Name the input before the action. Give a condition before its consequence.
3. Use the same noun for the same object. Prefer noun groups of three words or fewer.
4. Define a longer technical name on first use. Use a short, unambiguous form after the definition.
5. Keep the articles and verbs that a reader needs. Avoid contractions and unexplained abbreviations.
6. Separate a measurement from its interpretation. Give the units, operating conditions and verification limit.
7. Examine each word in its sentence. Compare its meaning and part of speech with the dictionary.

Review paragraphs, tables, illustration labels and generated descriptions as separate surfaces.
Do not change code, interface names, file contents, quoted output or historical measurements to meet a prose target.
Keep original spellings for domain terms such as *fibre*. Record exceptions in the [glossary](../glossary.md).

Technical vocabulary, equations and BCP 14 statements follow the [project standard](../specification.md).
Automation can identify candidates for review. It cannot determine the intended meaning of a word.

## Check the language

Use Python 3.12 in the [site environment](../api.md#build-the-documentation-site).
Run `make docs-ste`. For an offline check, use `make docs-ste STE_PDF=/absolute/path/to/issue9.pdf`.
If the file is absent, the tool reads the official PDF from ASD into memory.
The [reader](../../python/sprezzatura/docs_tools/ste_dictionary.py) checks the document hash and the extraction result.
Keep the PDF and the dictionary outside Git.

The [checker](../../python/sprezzatura/docs_tools/ste_audit.py) reads the first column of PDF pages 149 through 434.
It retains the word forms, parts of speech and page numbers.
The 2,198 rows include separate entries for different parts of speech.
Row counts differ from the word counts in the introduction.

Review prefixes and discontinuous phrases in context. The checker identifies some possible constructions.
A match alone cannot establish the correct meaning or grammatical function.

### Read the reports

Open `build/ste-audit` after the check.

| Report | What to check |
| --- | --- |
| `coverage.tsv` | Examine each source and its counts. A notebook cell has its own row. |
| `vocabulary.tsv` | Find the term. The signs identify positive and negative entries. The number after `@` identifies the PDF page. |
| `review.jsonl` | Read the path, line, key, references and text. The line identifies the block in the extracted text. |
| `summary.json` | Compare the totals for each language check. |
| `changes.json` | Examine the increases and decreases for each document. |
| `candidate.json` | Compare the counts with the [review record](../../records/ste-review.json). |

The vocabulary keys identify three types of questions. A construction can overlap individual words in the counts.

- `o` means that the dictionary lists only negative entries for this form.
- `m` identifies a form with different decisions or a construction that needs a review in context.
- `u` means that the checker did not find the form.

For example, the noun *file* in a file path has a technical meaning.
The entry for the verb cannot decide whether that noun is correct.
Use the [glossary](../glossary.md) to identify the object or operation.
If a general word changes the meaning, write a different sentence.

The check includes Markdown, notebook Markdown cells, SVG labels, public API comments and the generated CLI and Python pages.
It includes historical documents and imported guides.
Keep the original evidence and the source pins intact.
For a change to a generated page, correct the source that supplies the text.
Code, equations, interface identifiers and uppercase BCP 14 keywords need separate checks.

### Review all 53 rules

Use the [official rules and dictionary](https://www.asd-ste100.org/assets/files/ASD-STE100_ISSUE9.pdf) for each changed passage.
The table gives the scope of the automatic checks. The last column gives the tasks for the second reader.

| Issue 9 rules | Automatic checks | Reader tasks |
| --- | --- | --- |
| 1.1–1.14 | Dictionary forms, common plurals, phrases and selected spelling and meaning checks | Verify each part of speech and meaning. Examine the category, form and consistency of each technical noun and verb. |
| 2.1–2.2 | Groups of four or more possible noun modifiers | Identify the noun group. Give a long official name in full before its abbreviation. |
| 3.1–3.7 | Verb forms and possible complex tenses, passive forms, verbal nouns and verbs with `-ing` | Distinguish actions, modifiers and technical names. Examine the actor and tense. |
| 4.1–4.5 | Contractions and some missing articles | Supply missing words. Check sentence order, lists and connections between ideas. |
| 5.1–5.5 | Possible instructions over 20 words, multiple actions, command form, condition order and notes | Identify each instruction. Check simultaneous actions and necessary conditions. Keep instructions out of notes. |
| 6.1–6.6 | Descriptions over 25 words and paragraphs over six sentences | Examine the topic, sequence, transitions and information that the reader needs first. |
| 7.1–7.3 | Possible incomplete warnings and cautions | Examine the hazard, applicable signal word, preventive action and consequence. |
| 8.1–8.7 | Semicolons and counts for common units, identifiers, quotations, parentheses and hyphens | Check punctuation, proper names, lists, abbreviations, labels and word boundaries. |
| 9.1–9.4 | Selected combinations of verbs and particles | Read the complete passage again. Check terminology, phrasing and technical meaning against the source. |

### Resolve a change

The fast workflow and the publication workflow check the complete corpus.
A vocabulary key counts uses in one document. A grammar key contains the rule number and a hash of the text.
A new key or a higher count stops the check. An obsolete entry also stops the check.

The record includes unresolved questions from the first audit. It gives no permission to use a term in a different sense.

1. Find the source in the report. Read the complete sentence and the applicable dictionary entry.
2. Correct the text. Compare commands, numbers and conditions with the source.
3. Repeat the check. For a necessary technical term, document its meaning and category in the glossary.
4. Compare the proposed record with the current record. Ask another reader to check each additional entry.
5. After review, update only the affected entries. Remove entries for issues that you corrected.
6. Repeat the check with the revised record. Include the review decision in the pull request.

The check cannot detect a different meaning of the same word at the same count.
A clean result cannot certify conformity.

The PDF reader needs its `crypto` extra to open Issue 9. Use the pinned requirements in each environment.

## Publish a change

1. Choose the owner. Update catalogue data for options, public headers for C and C++ and Python definitions for SDK signatures.
2. Add a Markdown page to the [index](../README.md) and the [navigation](../../tools/docs-ui/navigation.yml) once.
3. Examine the label in [the reference generator](../../python/sprezzatura/docs_tools/generate_reference.py). Mark studies, historical pages and proposals explicitly.
4. Use synthetic data in diagrams. Include alternative text and explain what the reader should compare.
5. Examine the new path and its failure case. Preserve the previous URLs, test data and normative IDs.
6. Run the commands below with the [site dependencies](../api.md#build-the-documentation-site) and the Linux workflow build.
7. Ask another reader to do the procedure. Request an independent check of the science.
8. Record the command, revision, result and missing evidence in the [handoff](../migration/STATUS.md).

```sh
make docs-audit docs-audit-test PYTHON=python3.12
make docs-ste PYTHON=python3.12
make docs-examples BUILD=build/cpp PYTHON=python3.12
make docs-site PYTHON=python3.12
make spec-check
```

The source audit checks examples and required index links. The portal tests parse Python and JSON examples. They check shell syntax with `bash -n`.
Syntax checks cannot establish that an example runs successfully.

The SDK check compares generated wrappers and checks command coverage.
The editorial check flags ambiguous wording and missing stage sections.
The site build rejects navigation gaps and broken rendered links. Examine the page on desktop and mobile.

Use a human review for meaning, local terminology, instructions, evidence and numerical claims.
