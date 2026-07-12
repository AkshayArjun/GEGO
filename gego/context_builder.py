"""Context assembly for the Gemma brain -- the deterministic "context manager".

Three layers of context feed the model each turn:
  1. KNOWLEDGE ("the bible"): stable facts loaded from gego/knowledge/*.md, concatenated
     into the system message (cached by Ollama, so it is cheap to resend every call).
  2. CONVERSATION MEMORY: a rolling window of recent user/assistant turns, so the brain
     remembers what was just asked/answered ("now what?").
  3. STATE: the fresh per-tick pose/obstacles/image/command (assembled in the node).

Long-term learned facts live in knowledge/memory.md and grow via REMEMBER (append + reload).
ROS-independent so it can be unit-tested.
"""
from __future__ import annotations

import os
from collections import deque
from typing import List, Dict


# PERSISTENT "common paradigms" -- how the robot senses/moves/plans. Loaded every run,
# environment-agnostic, human-authored & version-controlled. Order matters (index first).
_BIBLE_ORDER = ['knowledge.md', 'sensors.md', 'motion.md', 'planning.md', 'strategies.md']


class KnowledgeBase:
    """Two tiers of knowledge:

      * PERSISTENT bible (files) -- common paradigms, reloaded from disk, always present.
      * EPISODIC session memory (RAM only) -- facts learned THIS run via REMEMBER. Kept in
        memory so it naturally resets on restart: environment-specific facts learned in one
        deployment must NOT leak into the next (a different building).
    """

    def __init__(self, knowledge_dir: str):
        self.dir = knowledge_dir
        self._bible = ''
        self.session_facts: List[str] = []      # episodic, RAM-only, wiped each run
        self.reload()

    def reload(self):
        parts: List[str] = []
        for fname in _BIBLE_ORDER:
            p = os.path.join(self.dir, fname)
            if os.path.exists(p):
                try:
                    body = open(p, encoding='utf-8').read().strip()
                except OSError:
                    continue
                if body:
                    parts.append(f'=== {fname} ===\n{body}')
        self._bible = '\n\n'.join(parts)

    def system_text(self) -> str:
        text = self._bible
        if self.session_facts:
            facts = '\n'.join(f'- {f}' for f in self.session_facts)
            text += ('\n\n=== SESSION MEMORY (learned this run only; resets on restart) ===\n'
                     + facts)
        return text

    def remember(self, fact: str) -> bool:
        """Add a fact to this run's episodic memory (RAM only -- gone on restart)."""
        fact = fact.strip()
        if not fact:
            return False
        if fact not in self.session_facts:
            self.session_facts.append(fact)
        return True


class ConversationMemory:
    """Rolling window of recent dialogue turns for the /api/chat messages array."""

    def __init__(self, max_turns: int = 8):
        # store individual messages; keep the last max_turns exchanges (user+assistant)
        self._turns = deque(maxlen=max_turns * 2)

    def add(self, role: str, content: str):
        if content:
            self._turns.append({'role': role, 'content': content})

    def messages(self) -> List[Dict[str, str]]:
        return list(self._turns)

    def clear(self):
        self._turns.clear()
