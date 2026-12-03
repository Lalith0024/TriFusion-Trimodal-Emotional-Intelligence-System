"""
src/live
────────
Live-session backend for the browser demo.

The browser runs the webcam preview and face-emotion model locally and sends
only emotion probabilities. This package handles everything that stays on the
server: voice emotion, speech-to-text, text emotion, fusion + incongruence,
and the WellnessAgent.

  config.py    settings read from the environment, wire limits
  schemas.py   Pydantic request / response contract
  models.py    lazy, load-once model bundle (or synthetic results in simulation)
  sessions.py  in-memory session store with TTL and a concurrency cap
  agent.py     background WellnessAgent runs (a tick never waits on the LLM)
  service.py   the operations behind the HTTP routes in src/api/live_routes.py

Nothing here is persisted: sessions, transcripts and agent state live in
process memory and are dropped when a session ends or expires.
"""
