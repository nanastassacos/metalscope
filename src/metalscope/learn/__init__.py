"""The jobs top and the CLI start (job.py's docstring walks through them):

- job.py: what every kind keeps, the GPU window's steps, and the concept kinds: ``concept learn``, ``concept
  calibrate``; lens_job.py: ``jlens learn``; window.py: the GPU window on oMLX or on a hosted engine;
- state.py: their state files, one job at a time, cancel; spawn.py: the server starting one, detached; command.py:
  each kind as a command; plan.py: what ``concept learn`` would do, or why it cannot;
- writer.py: the served model writes a new concept's spec, 16 matched pairs (N_PAIRS) and about 60 two-option task
  items (and the instructions it was sent, writing.json); supplied, shipped and a model's own texts are read and checked
  here;
- gpu.py: ``concept learn``'s GPU child, every measurement on one model load;
- decide.py: the items the push is tested on, the push both ways, the early stops ("can't be steered") and the
  nearest existing concepts;
- calibrate.py: the chat dose from conversations behind a plain system prompt, graded by the served model; chat
  requests only; grade.py: asking the served model to grade, and reading its grades back;
- lens_fit_gpu.py: ``jlens learn``'s GPU child.
"""
