"""Exercise a short train/save/load/evaluate cycle when training extras are installed."""

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("tensorboard")


def test_training_and_saved_policy_evaluation(tmp_path):
    script = Path(__file__).resolve().parents[1] / "train.py"
    run_dir = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(script), "train", "--output-dir", str(run_dir),
         "--total-timesteps", "120", "--max-steps", "4", "--eval-freq", "60",
         "--eval-episodes", "2", "--exploration-fraction", "0.5"],
        check=True, capture_output=True, text=True,
    )
    settings = json.loads((run_dir / "config.json").read_text())
    assert settings["action_masking"] is False
    assert settings["env_id"] == "rware-tiny-1ag-v2"
    assert settings["request_queue_size"] == 2
    assert settings["target_deliveries"] == 3
    assert settings["max_steps"] == 4
    assert settings["exploration_fraction"] == 0.5
    assert settings["exploration_initial_eps"] == 1.0
    assert settings["exploration_final_eps"] == 0.05
    assert (run_dir / "best_model.zip").is_file()
    assert (run_dir / "final_model.zip").is_file()
    from stable_baselines3 import DQN
    model = DQN.load(run_dir / "final_model.zip")
    assert model.exploration_fraction == 0.5
    assert model.exploration_schedule(0.75) == pytest.approx(0.525)
    assert list((run_dir / "tensorboard").rglob("events.out.tfevents.*"))
    result = subprocess.run(
        [sys.executable, str(script), "evaluate", str(run_dir), "--model", "best",
         "--episodes", "2", "--seed", "100000", "--trace"],
        check=True, capture_output=True, text=True,
    )
    assert "Episode 1 (seed 100000)" in result.stdout
    assert "Episode 2 (seed 100001)" in result.stdout
    assert "step=1 actions=(" in result.stdout
    assert "positions=" in result.stdout


def test_recorded_training_episodes_replay_seeded_and_unseeded_resets(tmp_path, capsys):
    from train import TrainingRecorder, make_env, replay
    from rware.warehouse import Action

    config = {"env_id": "rware-tiny-1ag-v2", "start_mode": "adjacent",
              "target_deliveries": 1, "max_steps": 3, "request_queue_size": 1}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    path = tmp_path / "training_episodes.jsonl"
    env = TrainingRecorder(make_env(config), path, record_every=10)
    try:
        for seed, actions in ((42, [Action.NOOP] * 3), (None, [Action.FORWARD]),
                              (None, [Action.NOOP] * 3)):
            env.reset(seed=seed)
            for action in actions:
                env.step(action.value)
    finally:
        env.close()

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(r["episode"], r["start_step"], r["deliveries"]) for r in records] == [(1, 0, 0), (2, 3, 1)]

    args = Namespace(run_dir=tmp_path, episodes=[2, 1], render=False, delay=0, trace=True)
    replay(args)
    output = capsys.readouterr().out
    assert "Training episode 2 (starts at step 3)" in output
    assert "step=1 actions=(FORWARD)" in output
    assert "reward=9.95 deliveries=1" in output
    assert "step=3 actions=(NOOP)" in output
