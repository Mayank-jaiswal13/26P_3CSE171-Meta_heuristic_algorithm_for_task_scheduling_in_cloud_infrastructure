"""Deterministic baseline schedulers: FCFS, Round Robin, and Longest-First Greedy."""

from __future__ import annotations

from typing import Sequence

from ..models import Task, VM

Assignment = list[int]


def fcfs(tasks: Sequence[Task], vms: Sequence[VM]) -> Assignment:
    """Schedule in input order onto the VM with the earliest projected finish."""
    loads = [0.0] * len(vms)
    assignment: Assignment = []
    for task in tasks:
        vm_index = min(range(len(vms)), key=lambda i: (loads[i], i))
        assignment.append(vm_index)
        loads[vm_index] += task.length_mi / vms[vm_index].mips
    return assignment


def round_robin(tasks: Sequence[Task], vms: Sequence[VM]) -> Assignment:
    """Assign tasks cyclically, ignoring VM speed and current load."""
    return [i % len(vms) for i in range(len(tasks))]


def longest_first(tasks: Sequence[Task], vms: Sequence[VM]) -> Assignment:
    """Sort tasks by length descending, then greedily assign each to earliest-finishing VM.

    Acts as a strong seeding schedule for GA and hybrid GA-PSO.
    Returns a valid assignment list indexed by original task position.
    """
    loads = [0.0] * len(vms)
    # Build sorted order: (original_index, task) by length descending
    order = sorted(range(len(tasks)), key=lambda i: tasks[i].length_mi, reverse=True)
    assignment = [0] * len(tasks)
    for task_idx in order:
        task = tasks[task_idx]
        best_vm = min(range(len(vms)), key=lambda j: loads[j] + task.length_mi / vms[j].mips)
        assignment[task_idx] = best_vm
        loads[best_vm] += task.length_mi / vms[best_vm].mips
    return assignment
