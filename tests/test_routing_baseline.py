"""The no-learning router: solves a task whose classes own private pixels, and is at
chance on one where no pixel belongs to a single class.

`routing_baseline` lets every pixel private to one class vote for that class.
It is the "which wire fired" baseline that any recognition claim has to beat.
"""
import numpy as np
import pytest

from bioneuron import pattern_battery as pb


def test_router_solves_a_hand_built_task_with_private_pixels():
    #               private   shared
    a = np.array([[1, 1, 0, 0, 1, 1]], bool)
    b = np.array([[0, 0, 1, 1, 1, 1]], bool)
    excl = pb.exclusive_pixels(np.vstack([a, b]))
    assert [e.tolist() for e in excl] == [[0, 1], [2, 3]]
    r = pb.routing_baseline([a, b], (0.0,), n=400, seed=0)
    assert r["0.00"] == 1.0


def test_router_solves_the_random_template_task():
    td = pb.task_def("random")
    excl = pb.exclusive_pixels(td.class_union())
    assert all(len(e) > 0 for e in excl), "every class should own a private pixel"
    r = pb.routing_baseline(td.exemplars, (0.0,), n=2000, seed=0)
    assert r["0.00"] >= 0.95


@pytest.mark.parametrize("task", ["rowcount", "hv4"])
def test_router_is_at_chance_without_private_pixels(task):
    td = pb.task_def(task)
    assert all(len(e) == 0 for e in pb.exclusive_pixels(td.class_union()))
    r = pb.routing_baseline(td.exemplars, (0.0,), n=4000, seed=0)
    assert abs(r["0.00"] - 1.0 / td.n_classes) < 0.05
