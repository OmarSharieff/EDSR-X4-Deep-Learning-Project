# Generative AI disclosure — EDSR-X4

**Course:** Deep Learning, Vrije Universiteit Brussel (2026–2027)  
**Tool used:** ChatGPT (OpenAI)

## Confirmed use and human review

ChatGPT was used to structure the project into implementation phases and assist with code development. All three team members participated in extensive manual review and inspection of AI-assisted code before submission. The team remains responsible for the code, experimental results and understanding of the implementation.

## Code and prompt records

The table is a working disclosure based on the available project conversation records. Complete the exact prompts from the original chats, confirm which generated code was retained or adapted, and narrow the file or function references to the actual affected sections. These entries are not a complete prompt log yet. Do not treat the descriptions below as verbatim prompts.

| Area | Code sections to confirm | Recorded nature of assistance | Exact user prompt(s) |
|---|---|---|---|
| Project planning | Project phase plan (not a code file) | Organizing the project into implementation phases | [Retrieve original prompt] |
| Phase 2 — Data engineering | `src/datasets/`, dataset download and verification scripts, configuration and dataset tests | ChatGPT supplied implementation code for preprocessing, augmentation, dataset classes and supporting scripts/tests | [Retrieve original prompt(s)] |
| Phase 3 — Model architecture | `src/models/residual_block.py`, `src/models/upsampler.py`, `src/models/edsr.py`, model exports and tests | ChatGPT supplied model implementation and verification code | [Retrieve original prompt(s)] |
| Phase 4 — Baselines and metrics | `src/baselines/`, `src/evaluation/`, evaluation scripts and associated tests | ChatGPT supplied baseline, metric, evaluator and visualization implementation guidance/code | [Retrieve original prompt(s)] |
| Phase 5 — Training integration | `src/training/`, `scripts/train.py`, associated utilities and tests (confirm affected files) | ChatGPT supplied training integration code and guidance | [Retrieve original prompt(s)] |
| Later phases and finalization | Confirm affected functions in training, evaluation, analysis, visualization, testing and execution scripts | Review later conversations for code generation, modifications and debugging; document actual retained assistance | [Retrieve original prompt(s)] |
| Documentation | `README.md`, `AI_DISCLOSURE.md` | ChatGPT assisted with technical documentation and organization of the disclosure | [Retrieve original documentation prompts] |

If several prompts affected a single file, list them separately or link to a numbered local prompt record containing the original text. Add any assistance by the other team members that is missing from this table. Do not include private credentials, patient data or unrelated conversation material.

## Report

The course permits generative AI in the project report only for paraphrasing and requires identification of the tool and prompt. All three members contributed significantly to the report. The team must separately confirm whether AI was used for report paraphrasing and record the actual prompts if applicable; report AI usage has not been established by the information supplied here.

## Completion before submission

- [ ] Replace every prompt placeholder with the actual relevant prompts or a reference to the included verbatim prompt log.
- [ ] Confirm the affected code sections and any additional AI use with all team members.
- [ ] Confirm report AI usage and disclosure in accordance with course instructions.
- [ ] Ensure all members can explain the submitted code and its relevance.
