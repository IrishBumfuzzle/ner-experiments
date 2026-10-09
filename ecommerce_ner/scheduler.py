"""Scheduled active-learning cycles with stopping criteria (AL guide step 6).

``CycleScheduler.tick()`` is one scheduling decision, so the same code runs
from cron (``ecommerce-ner schedule --once``, e.g. ``*/30 * * * *``) or as a
long-running background worker (``ecommerce-ner schedule --interval 1800``):

    no queue yet            -> run a sampling-only cycle (steps 1-3)
    >= min_new trainable annotations since the last cycle
                            -> full cycle: retrain on them, gate on gold, and
                               write the next queue
    otherwise               -> wait

It stops (``should_stop`` / ``tick`` returns ``None`` with a reason) when any
criterion fires: ``max_cycles`` reached, ``patience`` consecutive cycles
without a model swap (the loop has plateaued), gate F1 >= ``target_f1``, or
the human label budget ``max_labels`` is spent. State (watermark, counters,
cycle history) persists in a JSON file so cron invocations continue where the
last one stopped.
"""

import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ecommerce_ner.active_learning import ActiveLearningOrchestrator, CycleResult, drop_heldout, filter_trainable

logger = logging.getLogger(__name__)


@dataclass
class StoppingCriteria:
    max_cycles: Optional[int] = None
    patience: Optional[int] = 3          # consecutive full cycles without a swap
    target_f1: Optional[float] = None    # stop once the gate F1 reaches this
    max_labels: Optional[int] = None     # human label budget


@dataclass
class SchedulerState:
    watermark: float = 0.0               # newest annotation timestamp already consumed
    cycles: int = 0                      # full (retraining) cycles
    sampling_cycles: int = 0
    no_swap_streak: int = 0
    labels_used: int = 0
    best_f1: float = 0.0
    stopped: Optional[str] = None
    history: List[Dict[str, Any]] = field(default_factory=list)


class CycleScheduler:
    """Decides when to run ``ActiveLearningOrchestrator.run_cycle``. See module docstring."""

    def __init__(
        self,
        orchestrator: ActiveLearningOrchestrator,
        annotations_path: Union[str, Path, None] = None,
        state_path: Union[str, Path, None] = None,
        criteria: Optional[StoppingCriteria] = None,
        min_new_annotations: int = 20,
        cycle_kwargs: Optional[Dict[str, Any]] = None,
    ):
        cfg = orchestrator.config
        self.orchestrator = orchestrator
        self.annotations_path = Path(annotations_path or cfg.output_dir / "human_annotations.json")
        self.state_path = Path(state_path or cfg.output_dir / "scheduler_state.json")
        self.criteria = criteria or StoppingCriteria()
        self.min_new_annotations = min_new_annotations
        self.cycle_kwargs = dict(cycle_kwargs or {})
        self.state = self._load_state()

    # -- persistence ---------------------------------------------------------

    def _load_state(self) -> SchedulerState:
        if self.state_path.exists():
            return SchedulerState(**json.loads(self.state_path.read_text(encoding="utf-8")))
        return SchedulerState()

    def save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dataclasses.asdict(self.state), indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    # -- decisions -------------------------------------------------------------

    def queue_path(self) -> Path:
        return Path(self.cycle_kwargs.get("queue_output")
                    or self.orchestrator.config.output_dir / "active_learning_queue.json")

    def new_annotations(self) -> List[Dict[str, Any]]:
        """Trainable (approved / corrected) annotations newer than the watermark.

        Items of the gold dev / test splits are excluded (they gate the cycle).
        """
        if not self.annotations_path.exists():
            return []
        items = json.loads(self.annotations_path.read_text(encoding="utf-8"))
        new = [a for a in filter_trainable(items) if float(a.get("timestamp", 0.0)) > self.state.watermark]
        return drop_heldout(new, self.orchestrator.config.output_dir)

    def should_stop(self) -> Optional[str]:
        c, s = self.criteria, self.state
        if s.stopped:
            return s.stopped
        if c.max_cycles is not None and s.cycles >= c.max_cycles:
            return f"max_cycles={c.max_cycles} reached"
        if c.patience is not None and s.no_swap_streak >= c.patience:
            return f"no model swap in {s.no_swap_streak} consecutive cycles (patience={c.patience})"
        if c.target_f1 is not None and s.best_f1 >= c.target_f1:
            return f"gate F1 {s.best_f1:.4f} >= target {c.target_f1}"
        if c.max_labels is not None and s.labels_used >= c.max_labels:
            return f"label budget {c.max_labels} spent"
        return None

    def tick(self) -> Dict[str, Any]:
        """One scheduling decision. Returns ``{"action": ..., ...}``."""
        reason = self.should_stop()
        if reason:
            self.state.stopped = reason
            self.save_state()
            return {"action": "stopped", "reason": reason}

        if not self.queue_path().exists():
            result = self.orchestrator.run_cycle(annotations=None, **self.cycle_kwargs)
            self.state.sampling_cycles += 1
            self._record(result, n_new=0)
            return {"action": "sampled", "result": dataclasses.asdict(result)}

        new = self.new_annotations()
        if len(new) < self.min_new_annotations:
            return {"action": "waiting", "new_annotations": len(new), "needed": self.min_new_annotations}

        if self.criteria.max_labels is not None:
            new = new[: max(0, self.criteria.max_labels - self.state.labels_used)]
        if not new:
            # Nothing to train on (e.g. min_new_annotations=0): a full cycle would
            # retrain on nothing and the watermark below would be undefined.
            return {"action": "waiting", "new_annotations": 0, "needed": max(1, self.min_new_annotations)}
        result = self.orchestrator.run_cycle(annotations=new, **self.cycle_kwargs)
        s = self.state
        s.cycles += 1
        s.labels_used += len(new)
        s.watermark = max(float(a.get("timestamp", 0.0)) for a in new)
        s.no_swap_streak = 0 if result.model_swapped else s.no_swap_streak + 1
        if result.model_swapped:
            s.best_f1 = max(s.best_f1, result.post_retrain_f1)
        else:
            s.best_f1 = max(s.best_f1, result.pre_retrain_f1)
        self._record(result, n_new=len(new))
        return {"action": "cycle", "result": dataclasses.asdict(result)}

    def _record(self, result: CycleResult, n_new: int) -> None:
        entry = {k: v for k, v in dataclasses.asdict(result).items() if k != "history"}
        entry.update(time=time.time(), n_new_annotations=n_new)
        self.state.history.append(entry)
        self.save_state()

    def run_forever(self, interval_s: float = 1800.0, max_ticks: Optional[int] = None) -> str:
        """Tick every ``interval_s`` seconds until a stopping criterion fires."""
        ticks = 0
        while True:
            out = self.tick()
            logger.info(f"[scheduler] {out['action']}: "
                        f"{ {k: v for k, v in out.items() if k not in ('action', 'result')} }")
            if out["action"] == "stopped":
                return out["reason"]
            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                return "max_ticks reached"
            time.sleep(interval_s)
