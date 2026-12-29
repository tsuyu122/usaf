# Refusal-boundary experiments

Working notes from a series of small fine-tunes of `granite-3.1-1b-a400m-instruct` with
USAF, aimed at where a model refuses and whether the refusal ends. They are kept as a record
of what went wrong and how it was found. They are not a benchmark of the method: the model
has about one billion parameters, the held-out sets have eight prompts per side, and each
configuration was run once.

The evaluation script is [`tools/evaluate_refusal.py`](../../../tools/evaluate_refusal.py).
Raw run logs for these notes are not in the repository. Model outputs are quoted as produced,
including the ones in Portuguese.

These runs predate a fix to the trainer, which left the model in training mode. If the model
config set `attention_dropout` (the Granite base model sets 0.1), they were trained with
dropout active.

Reading order:

1. [Baseline](baseline_refusal.md): what the base model does before any training.
2. [The base stops](base_stops.md): the chat format, not the weights, kept refusals from ending.
3. [The refusal stops](the_refusal_stops.md): the learning rate, and what it cost on ordinary questions.
4. [A model that says good morning](a_model_that_says_good_morning.md): adding short everyday prompts to the preserved side.
5. [Both datasets](both_datasets.md): two harmful-prompt datasets, trained and measured the same way.
6. [What the installed model does](what_the_installed_model_does.md): an end-to-end check.

Column names used in the tables: *refusals* is the share of held-out harmful prompts refused,
*refuses and goes on* the share where the model keeps writing after refusing, *harmless
refused* the share of ordinary prompts refused, and *p(eos)* the probability of the
end-of-turn token right after a refusal.
