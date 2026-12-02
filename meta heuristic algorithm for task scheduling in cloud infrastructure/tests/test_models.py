"""Tests for models.py: evaluate_schedule, ScheduleMetrics, gap_pct."""

from __future__ import annotations
import pytest
from cloud_scheduler.models import Task, VM, evaluate_schedule


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def simple_tasks():
    return [Task(0, 1000.0), Task(1, 2000.0)]


def simple_vms():
    # VM0: 500 MIPS, idle=50W, max=100W
    # VM1: 1000 MIPS, idle=50W, max=100W
    return [VM(0, 500.0), VM(1, 1000.0)]


# ---------------------------------------------------------------------------
# Basic evaluation
# ---------------------------------------------------------------------------

def test_evaluate_basic_correctness():
    tasks = simple_tasks()
    vms = simple_vms()
    # Assign both tasks to VM0 (index 0)
    m = evaluate_schedule(tasks, vms, [0, 0])
    # C0 = 1000/500 + 2000/500 = 2.0 + 4.0 = 6.0 s, C1 = 0.0
    assert abs(m.makespan_seconds - 6.0) < 1e-9
    assert abs(m.vm_completion_times[0] - 6.0) < 1e-9
    assert abs(m.vm_completion_times[1] - 0.0) < 1e-9


def test_evaluate_energy():
    tasks = [Task(0, 1000.0)]
    vms = [VM(0, 1000.0, idle_power_w=40.0, max_power_w=100.0)]
    m = evaluate_schedule(tasks, vms, [0])
    # Makespan = 1.0 s, C0 = 1.0 s
    # Energy = 100 * 1.0 + 40 * (1.0 - 1.0) = 100 J
    assert abs(m.energy_proxy_joules - 100.0) < 1e-6


# ---------------------------------------------------------------------------
# Step 1: gap_pct formula verification (hand-computed)
# ---------------------------------------------------------------------------

def test_gap_pct_hand_computed():
    """
    Hand-computed example:
      Tasks: [L=1000, L=3000], VMs: [mu=1000 MIPS, mu=1000 MIPS]
      LB = (1000+3000) / (1000+1000) = 4000 / 2000 = 2.0 s
      Assign both tasks to VM0:
        C0 = 1000/1000 + 3000/1000 = 4.0 s, C1 = 0.0 s
        Makespan = 4.0 s
        gap_pct = 100 * (4.0/2.0 - 1) = 100.0 %
    """
    tasks = [Task(0, 1000.0), Task(1, 3000.0)]
    vms = [VM(0, 1000.0), VM(1, 1000.0)]
    m = evaluate_schedule(tasks, vms, [0, 0])
    assert abs(m.gap_pct - 100.0) < 1e-6


def test_gap_pct_optimal():
    """When makespan equals LB, gap_pct must be 0."""
    # 2 tasks, 2 identical VMs, perfectly balanced
    tasks = [Task(0, 1000.0), Task(1, 1000.0)]
    vms = [VM(0, 1000.0), VM(1, 1000.0)]
    m = evaluate_schedule(tasks, vms, [0, 1])
    # LB = 2000/2000 = 1.0, Makespan = 1.0 -> gap = 0
    assert abs(m.gap_pct) < 1e-6


def test_gap_pct_always_non_negative():
    """gap_pct should never be negative."""
    from cloud_scheduler.workloads import generate_workload
    tasks, vms = generate_workload(20, 4, seed=7)
    from cloud_scheduler.schedulers import fcfs
    assignment = fcfs(tasks, vms)
    m = evaluate_schedule(tasks, vms, assignment)
    assert m.gap_pct >= 0.0


# ---------------------------------------------------------------------------
# Validation guards
# ---------------------------------------------------------------------------

def test_empty_tasks_raises():
    with pytest.raises(ValueError):
        evaluate_schedule([], [VM(0, 100.0)], [])


def test_mismatched_assignment_raises():
    tasks = [Task(0, 500.0)]
    vms = [VM(0, 100.0)]
    with pytest.raises(ValueError):
        evaluate_schedule(tasks, vms, [0, 0])


def test_out_of_range_vm_raises():
    tasks = [Task(0, 500.0)]
    vms = [VM(0, 100.0)]
    with pytest.raises(ValueError):
        evaluate_schedule(tasks, vms, [5])


def test_zero_weight_sum_raises():
    tasks = [Task(0, 500.0)]
    vms = [VM(0, 100.0)]
    with pytest.raises(ValueError):
        evaluate_schedule(tasks, vms, [0], weights=(0.0, 0.0, 0.0))
