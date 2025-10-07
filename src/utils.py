import time
import psutil
import os
from typing import Dict, Any, Optional


class PerformanceProfiler:
    """Profiler to track performance metrics for speaker verification system."""
    
    def __init__(self, enabled_metrics: Dict[str, bool] = None):
        self.enabled_metrics = enabled_metrics or {
            "preprocessing": True,
            "feature_extraction": True,
            "model_training": True,
            "verification": True
        }
        self.metrics = {}
        self._start_times = {}
        self._start_cpu_times = {}
        
    def start_timing(self, operation: str):
        """Start timing an operation."""
        if not self.enabled_metrics.get(operation, False):
            return
            
        self._start_times[operation] = time.perf_counter()
        self._start_cpu_times[operation] = time.process_time()
        
    def end_timing(self, operation: str):
        """End timing an operation and store metrics."""
        if not self.enabled_metrics.get(operation, False):
            return
            
        if operation not in self._start_times:
            return
            
        end_time = time.perf_counter()
        end_cpu_time = time.process_time()
        
        duration = end_time - self._start_times[operation]
        cpu_time = end_cpu_time - self._start_cpu_times[operation]
        
        self.metrics[f"{operation}_time"] = duration
        self.metrics[f"{operation}_cpu_time"] = cpu_time
        
        del self._start_times[operation]
        del self._start_cpu_times[operation]
        
    def get_metrics(self) -> Dict[str, Any]:
        """Get all collected metrics."""
        return self.metrics.copy()
        
    def reset(self):
        """Reset all metrics."""
        self.metrics.clear()
        self._start_times.clear()
        self._start_cpu_times.clear()