# Teaching notebooks

This repository contains student exercises, not a collection of completed demos.

- Preserve the original teaching sequence, explanations, examples, and student tasks when fixing dependencies or APIs. Split setup, inspection, modification, execution, and comparison into understandable notebook steps.
- Keep `UNCOMMENT HERE`, TODOs, commented code scaffolds, and deliberate blanks for students. Do not silently solve them, replace them with a vague instruction, or remove them to make a notebook execute without intervention.
- In new notebooks, distinguish worked examples from clearly stated student exercises. Include the code scaffolding and comparison/inspection questions students need to do the work.
- Keep technical corrections (reproducible splits, valid diffusion schedules/checkpoints, correct loss masking, supported APIs, and bounded retries). Adapt the exercise around a correction instead of deleting the exercise.
- Keep shared course configuration in `.env` and `lab_helpers.configure()`. Do not reintroduce obsolete anonymous login calls or embed API keys in notebook code. Preserve the course dashboard sign-in instructions unless asked to change them.
- Keep notebooks in English, with empty outputs and execution counts. Use stable cell IDs for tests instead of positional indices.
- Test starter notebooks as starter notebooks. Test completed exercises in temporary/in-memory copies; never save completed answers back into the student notebook just to pass a check.
- Run appropriate local tests and notebook checks. Do not add CI workflows unless explicitly requested.
