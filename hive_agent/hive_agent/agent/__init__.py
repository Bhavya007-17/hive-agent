"""B4: the agent loop. The model decides each next step by calling one typed tool built from the body's capabilities
(tools.py); code checks every call before it runs (safety.py) and returns what the sensors measured (runtime.py);
success is only a verifier passed on fresh sensor data. Without a model, a deterministic policy runs the same tools
(fallback.py), labelled fallback. The loop itself is loop.py. No car ids here (rule 7)."""
