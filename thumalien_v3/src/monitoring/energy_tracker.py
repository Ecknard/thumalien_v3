"""
src/monitoring/energy_tracker.py
Tracking énergétique via CodeCarbon avec fallback gracieux.
"""
import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from config import get_settings

logger = logging.getLogger(__name__)


def _try_codecarbon():
    try:
        from codecarbon import EmissionsTracker
        return EmissionsTracker
    except ImportError:
        return None


class EnergyTracker:
    def __init__(self):
        settings = get_settings()
        self.project_name = settings.codecarbon_project
        self.output_dir = settings.codecarbon_output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports: list[dict] = []
        self._Tracker = _try_codecarbon()
        self._available = self._Tracker is not None
        if not self._available:
            logger.warning("CodeCarbon absent. pip install codecarbon")

    @contextmanager
    def track(self, task_name: str, n_samples: int = 0):
        start = time.time()
        start_dt = datetime.now(timezone.utc)
        if self._available:
            tracker = self._Tracker(
                project_name=f"{self.project_name}_{task_name}",
                output_dir=str(self.output_dir),
                log_level="error", save_to_file=True,
            )
            tracker.start()
            try:
                yield
            finally:
                emissions = tracker.stop() or 0.0
                duration = time.time() - start
                energy_kwh = getattr(getattr(tracker, "_total_energy", None), "kWh", 0.0) or 0.0
                self._record(task_name, start_dt, duration, float(emissions), float(energy_kwh), n_samples)
        else:
            try:
                yield
            finally:
                self._record(task_name, start_dt, time.time()-start, 0.0, 0.0, n_samples)

    def _record(self, task, start_dt, duration, emissions, energy_kwh, n_samples):
        r = {"task":task,"start_time":start_dt.isoformat(),"end_time":datetime.now(timezone.utc).isoformat(),
             "duration_seconds":round(duration,3),"emissions_kg_co2":round(emissions,8),
             "energy_kwh":round(energy_kwh,8),"n_samples":n_samples,"codecarbon_available":self._available}
        self.reports.append(r)
        logger.info("⚡ [%s] %.2fs | %.6f kg CO₂", task, duration, emissions)

    def get_summary(self) -> dict:
        if not self.reports:
            return {"total_emissions_kg_co2":0,"total_duration_seconds":0,"tasks":[]}
        return {
            "total_emissions_kg_co2": round(sum(r["emissions_kg_co2"] for r in self.reports), 8),
            "total_duration_seconds": round(sum(r["duration_seconds"] for r in self.reports), 2),
            "total_energy_kwh": round(sum(r["energy_kwh"] for r in self.reports), 8),
            "num_tasks": len(self.reports),
            "tasks": self.reports,
        }

    def save_report(self, filename: str = "energy_report.json") -> Path:
        path = self.output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.get_summary(), f, indent=2)
        return path

    def track_function(self, task_name: str, n_samples: int = 0):
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                with self.track(task_name, n_samples=n_samples):
                    return func(*args, **kwargs)
            return wrapper
        return decorator
