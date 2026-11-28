# ADR 0007: Quiz Agent

- **Status:** Accepted (2026-11-28)

## Workflows

- `generate_quiz`: `validate_request → retrieve_context → generate_quiz → finalize`.
- `submit_quiz`: `validate_request → grade_quiz → finalize`. Phase 5 inserts `analyse_performance` after `grade_quiz`.
- `validate_request` checks that the course belongs to the student and that every requested topic is one of the course's topics. A course with no topics gets a clear message, because every question must carry a topic for the analytics to mean anything.

## Retrieval for quizzes

`retrieve_context` searches once per topic, with the topic's "name: description" as the query, through the Research Agent's `retrieve_for_topic`. Within each topic, passages tagged with that topic come first. The per-topic lists are then interleaved, so every topic is represented, and capped at 12 passages (8 is the target for one or two topics). Source ids are renumbered S1…Sn after merging. A topic with no material is dropped with a warning; if no topic has material, the run stops with an error and no LLM call is made.

## Generation

- **One request per quiz.** The model returns a `QuizDraft` (structured output, one repair round-trip). The draft schema is deliberately lenient (`options: list[str]`, `correct_option: str`), so one malformed question is dropped instead of failing the whole reply.
- **Checks on every question:** a topic id from the request; a stem of 5–1,500 characters; exactly four distinct, non-empty options of at most 500 characters; no "all/none/both of the above" or "A and B" options (they break when options are shuffled); one correct letter A–D; an explanation; and at least one source id that was actually provided. Letter prefixes such as "A)" are stripped from options.
- **No repeats.** A question's fingerprint is a hash of its normalised stem and correct answer. It must not match any question in the student's last 50 quizzes for the course. The stems of the last 10 quizzes are also listed in the prompt as "avoid", so the model rarely wastes questions on repeats.
- **Regenerate once, never pad.** If fewer questions than requested pass, one more request asks for exactly the shortfall. A remaining shortfall becomes a warning ("Only 4 of 5 questions passed the quality checks"). If none pass, the run returns an error and nothing is saved. A failure of the second request keeps the first batch.
- **Shuffled options.** Options are shuffled with a seed taken from the fingerprint. Models tend to put the right answer first, which a student would learn to exploit; the seeded shuffle spreads answers over A–D and is reproducible. Rationales move with their options.
- **Difficulty.** For easy, medium or hard quizzes every question gets the requested difficulty. For mixed quizzes the model's per-question difficulty is kept (medium when it gives something unusable).
- **Retries.** `generate_quiz` has the same `RetryPolicy` as `answer_question` (retryable LLM errors only). A used-up quota is not retried and the student sees when it resets.

## Answer keys

The answer key, explanations, rationales and sources are stored only in `quizzes`. The UI receives a `QuizView`, which the repository builds from a projection that excludes those fields at the database level. Feedback with correct answers exists only in a `GradingResult`, after an attempt is submitted.

## Grading

- **Pure code, no LLM call:** instant, free, and the score can't be argued with. Explanations were written and stored with the questions.
- **Retakes are allowed, double submits are not.** This deviates slightly from the original "refuse a second submission". Each submission carries the attempt number the student is submitting; it must equal the next attempt number for that quiz, so a repeated or stale submission is refused with "This attempt has already been submitted", and the unique `(quiz_id, attempt_no)` index rejects a concurrent duplicate. A deliberate retake gets the next attempt number. Phase 5 decides how retakes count in the analytics.
- `started_at` comes from the client, so it is clamped to between the quiz's creation and now.
- Feedback lists each question's sources (document, pages, excerpt). Sources whose document has since been deleted are left out.

## Consequences

- A quiz costs one request on a good day and two at most, which matters on free-tier limits.
- Question quality still depends on the model. The rule checks catch structural problems, not a wrong key the sources don't support. The architecture's optional second-pass verification for hard questions is not implemented; it would double the cost of a quiz.