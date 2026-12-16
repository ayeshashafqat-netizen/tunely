"""Tunely — run hundreds of RAG and fine-tuning configs at once, steer them live, get the best one back."""

from .agent import AutoPilot, Decision, Goal
from .budget import Budget, BudgetExhausted
from .experiment import Experiment, Results, RunHandle, make_chunks
from .spec import (
    Choice,
    ConfigSet,
    Fixed,
    GridSearch,
    IntUniform,
    LogUniform,
    RandomSearch,
    Uniform,
)
from .worker import Chunk, ChunkResult, TaskCancelled, TaskContext, Worker

__version__ = "0.1.0"

__all__ = [
    "AutoPilot", "Budget", "BudgetExhausted", "Choice", "Chunk", "ChunkResult", "ConfigSet", "Decision",
    "Experiment", "Fixed", "Goal", "GridSearch", "IntUniform", "LogUniform", "RandomSearch", "Results",
    "RunHandle", "TaskCancelled", "TaskContext", "Uniform", "Worker", "make_chunks",
]
