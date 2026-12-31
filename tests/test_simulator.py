import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from simulator import HOUR, Config, Job, Simulator
import pytest


def cfg(**k):
    return Config(**{**dict(nodes=4, horizon_s=48 * HOUR), **k})


def run(policy, c, jobs):
    return Simulator(jobs, [], [], policy, c).run()


def big(ckpt=True, age=5):
    return Job("a", 2, 16, 20 * HOUR, ckpt, 0, age * HOUR)


def test_no_patch_finishes_all_work():
    r = run("none", cfg(), [big()])
    assert r["useful_gpuh"] == pytest.approx(15 * 16) and r["lost_gpuh"] == 0


def test_kill_all_loses_only_work_since_checkpoint():
    assert run("kill_all", cfg(), [big()])["lost_gpuh"] == pytest.approx(1 * 16)


def test_job_without_checkpoints_loses_everything():
    assert run("kill_all", cfg(), [big(False)])["lost_gpuh"] == pytest.approx(5 * 16)


def test_checkpoint_aware_evicts_right_after_save():
    r = run("checkpoint_aware", cfg(), [big()])
    assert r["lost_gpuh"] == pytest.approx(0, abs=1e-6)
    assert r["t100_h"] == pytest.approx(1.5)  # 1 h to the next save + 0.5 h patch


def test_wait_evicts_at_deadline():
    r = run("wait", cfg(deadline_s=2 * HOUR), [big()])
    assert r["t100_h"] == pytest.approx(2.5) and r["evictions"] == 1


@pytest.mark.parametrize("p", ["kill_all", "rolling_random", "rolling_least_loss", "rolling_cordon", "wait", "checkpoint_aware"])
def test_every_policy_patches_every_node_and_work_is_conserved(p):
    r = run(p, cfg(), [big(), Job("b", 1, 3, 30 * HOUR, False, 0, HOUR)])
    assert r["all_patched"]
    assert r["useful_gpuh"] <= 15 * 16 + 29 * 3 + 1e-6


def test_finish_and_eviction_at_the_same_moment():
    r = run("checkpoint_aware", cfg(), [Job("a", 2, 16, 6 * HOUR, True, 0, 5 * HOUR)])
    assert r["evictions"] == 0 and r["useful_gpuh"] == pytest.approx(16)
